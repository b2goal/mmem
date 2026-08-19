# RFC: Rust host với Python model worker qua ZeroMQ

**Trạng thái:** Proposed — design review, chưa được phép triển khai production

**Ngày:** 2026-08-18

**Phạm vi:** runtime, process lifecycle, model isolation, Codex integration và packaging

**Không đổi trong RFC này:** MCP tool names/schemas, hook payload contract, SQLite/JSONL data format

## 1. Tóm tắt quyết định

mmem sẽ tiến tới một runtime local theo mô hình:

```text
Codex / CLI / hook
        │
        ▼
mmem.exe (Rust shim, ngắn hạn)
        │ local IPC + lease
        ▼
mmem.exe host (Rust, start-on-demand, có TTL)
        ├── store / queue / index / retrieval
        └── ZeroMQ control + data nhỏ
                 │
                 ▼
           Python model worker
                 └── artifact file/mmap khi payload lớn
```

Các quyết định chính:

1. Một binary Rust đa chế độ: `mmem mcp`, `mmem hook`, `mmem host`, `mmem doctor`,
   `mmem init --codex`.
2. Rust host được tạo tự động ở request đầu tiên; không cài Windows Service, không boot cùng OS,
   không yêu cầu terminal chạy sẵn.
3. Python chỉ giữ tokenizer/model/inference. Python không sở hữu store, index, TTL hay subprocess policy.
4. Rust và Python trao đổi qua ZeroMQ; payload nhỏ inline, payload lớn dùng artifact file được tham chiếu
   qua ZeroMQ.
5. Model worker và Rust host có TTL độc lập. Rust quản lý toàn bộ Python process tree bằng Windows
   Job Object hoặc process group tương đương trên Unix.
6. MCP là interface bắt buộc với Codex. Hooks là tùy chọn cho auto-ingest. Plugin là lớp packaging và
   phân phối, không phải dependency runtime bắt buộc.
7. Giữ nguyên MCP contract và data format trong giai đoạn chuyển đổi để rollback và chạy song song.

## 2. Bối cảnh và vấn đề

### 2.1 Kiến trúc hiện tại

mmem hiện có hai lớp Python:

```text
Codex
  ├── stdio: Python MCP process theo session/turn
  │                │
  │                ▼
  │          Python memory daemon
  │
  └── Streamable HTTP: Python MCP gateway chạy lâu dài
                           │
                           ▼
                     Python memory daemon
```

Memory daemon hiện sở hữu `MemoryService`, store, queue/index worker, retrieval và model embedding.
Thiết kế này đã giải quyết được nhiều vấn đề quan trọng:

- singleton daemon qua locator/port/token;
- start-on-demand qua `ensure()`;
- durable append trước ACK;
- bounded queue, debounce và project dedup;
- count-based reconcile;
- SQLite/JSONL append-only và curation sidecar;
- MCP adapter mỏng, không load model trực tiếp.

Các phần trên cần được giữ về mặt hành vi khi port sang Rust.

### 2.2 Vấn đề còn lại

- Codex có thể tạo một stdio MCP runtime/process theo session hoặc turn. Nếu launcher là Python, chi phí
  idle vẫn đáng kể và process bị giữ lại sẽ tích lũy RAM.
- Streamable HTTP loại bỏ stdio process nhưng hiện yêu cầu một gateway được bootstrap thủ công hoặc chạy
  lúc startup, không đúng yêu cầu on-demand.
- Model, store và control plane cùng nằm trong Python daemon. Native crash từ OpenVINO/GPU có thể làm chết
  cả memory runtime.
- Model lifetime đang gắn với daemon lifetime; không thể unload model mà vẫn giữ store/index control plane nhẹ.
- Public installation phụ thuộc Python environment và native dependency resolution.

Vấn đề lifecycle tương tự đã được báo cáo trong
[openai/codex#32797](https://github.com/openai/codex/issues/32797). PR
[openai/codex#19753](https://github.com/openai/codex/pull/19753) thêm cleanup cho một số shutdown path,
nhưng không thay đổi ownership MCP theo session. Một candidate community implementation về shared STDIO
pool tồn tại tại
[mvpereira-git/codex@8111173](https://github.com/mvpereira-git/codex/commit/81111731a1929e7f9282bd2a7a06de2272de3e67),
nhưng chưa phải upstream release.

## 3. Goals và non-goals

### Goals

- Python/model process count luôn bị chặn trên: mặc định tối đa một worker cho một compatible model identity.
- Không có Python process trước model request đầu tiên.
- Hết idle TTL thì model worker bị shutdown và reap đầy đủ.
- Codex có thể spawn nhiều shim nhưng mọi shim dùng chung một Rust host/model worker.
- Hook không bao giờ load model hoặc chờ indexing.
- Model crash không làm mất store và không làm chết Rust host.
- Cài đặt một lệnh, không yêu cầu Python hệ thống hay service thủ công.
- Giữ tương thích với memory data và MCP tools hiện tại.

### Non-goals v1

- Không cung cấp ZeroMQ endpoint qua mạng public.
- Không cluster, multi-node hoặc remote GPU scheduling.
- Không đổi ranking algorithm trong cùng migration lifecycle.
- Không đổi MCP tool names hoặc schemas.
- Không buộc ChatGPT web hỗ trợ local model; mục tiêu đầu là Codex Desktop/CLI/IDE local.
- Không ép toàn bộ runtime thành một file `.exe` duy nhất.

## 4. Process model

### 4.1 Một binary, nhiều mode

```text
mmem.exe mcp --stdio       MCP adapter; sống theo connection Codex
mmem.exe hook <event>      hook adapter; hard timeout, thoát nhanh
mmem.exe host              singleton local control/data host
mmem.exe doctor            process/runtime/model diagnostics
mmem.exe init --codex      install MCP/hooks/plugin wiring có xác nhận
mmem.exe stop              graceful shutdown host và worker
```

`mcp` và `hook` không được import Python, load model hoặc mở store trực tiếp. Chúng chỉ:

1. tìm host qua locator/local endpoint;
2. single-flight spawn host nếu chưa có;
3. acquire lease;
4. gửi request;
5. release lease và thoát.

### 4.2 Tại sao vẫn cần host sống qua turn

Muốn reuse model hoặc queue giữa nhiều Codex turn thì phải có một owner sống qua các turn. Không có owner
lâu dài đồng nghĩa mỗi turn phải load Python/model lại.

Rust host là một on-demand resident process, nhưng không phải OS service:

- không đăng ký startup;
- request đầu tiên tự spawn;
- không active request/lease thì tự tắt theo TTL;
- có lệnh stop/doctor rõ ràng;
- không mở public port.

### 4.3 State machine của host

```text
Absent ──spawn──> Starting ──ready──> Ready ──idle TTL──> Draining ──> Exited
                    │                   ▲                    │
                    └──── failure ──────┴──── new lease ─────┘
```

Invariant:

- locator chỉ được publish sau khi bind endpoint thành công;
- nhiều shim cùng khởi động chỉ tạo một host;
- host không drain khi `active_leases > 0`, request đang chạy, hoặc queue chưa flush;
- request mới trong `Draining` hủy idle shutdown nếu drain chưa commit;
- stale locator được xác minh bằng PID + process start identity, không chỉ PID.

### 4.4 State machine của model worker

```text
Stopped ──first model call──> Starting ──hello/ready──> Ready
   ▲                             │                       │
   │                             └── crash/timeout ──────┤
   └──── shutdown/reap <── Draining <── model idle TTL ──┘
```

Invariant:

- startup là single-flight: N request đồng thời await cùng một worker startup;
- chỉ `Ready` worker nhận inference request;
- worker identity bao gồm model, backend, quantization, device và protocol version;
- worker mismatch tạo worker identity khác hoặc yêu cầu drain worker cũ, không silently reuse;
- embed request idempotent có thể retry tối đa một lần sau crash;
- shutdown luôn gồm signal, grace wait, terminate tree và wait/reap.

## 5. Ownership và cleanup

### Windows

Rust host tạo Windows Job Object và assign Python worker cùng mọi descendants. Job Object bật
`KILL_ON_JOB_CLOSE`. Shutdown path:

1. ngừng nhận model request mới;
2. gửi ZeroMQ `shutdown`;
3. đợi `shutdown_ack` trong grace period;
4. đợi process exit;
5. nếu timeout, terminate Job Object;
6. wait/reap và ghi exit reason;
7. chỉ sau đó chuyển worker state thành `Stopped`.

Rust MCP/hook shim không spawn Python và có hard self-timeout để không trở thành process bị giữ vô hạn.

### Unix

Dùng process group/session riêng; ưu tiên pidfd khi nền tảng hỗ trợ. Shutdown phải terminate cả group và
wait child, không chỉ gửi signal cho PID cha.

## 6. IPC boundaries

### 6.1 Shim ↔ Rust host

Đây là local control plane giữa hai Rust process:

- Windows: named pipe với user ACL là lựa chọn ưu tiên;
- Unix: Unix domain socket;
- loopback TCP + random token là fallback để giảm rủi ro portability.

Protocol này mang MCP-forwarded requests, hook events, health, stats và lease operations. Nó không được
expose ra Internet.

### 6.2 Rust host ↔ Python worker

Dùng ZeroMQ `ROUTER/DEALER`, không dùng `REQ/REP`. `REQ/REP` khóa strict send/receive order và gây khó
cho cancel, heartbeat, concurrent requests và worker restart.

Message encoding v1: versioned MessagePack multipart. JSON chỉ dùng trong diagnostics vì vector binary
không nên base64 hóa.

Request envelope:

```json
{
  "version": 1,
  "request_id": "uuid",
  "op": "embed",
  "deadline_ms": 120000,
  "model_identity": "bge-m3/openvino/int4/GPU",
  "payload": { "kind": "inline", "texts": ["..."] }
}
```

Response envelope:

```json
{
  "version": 1,
  "request_id": "uuid",
  "ok": true,
  "dimension": 1024,
  "payload": { "kind": "inline", "vectors": "<binary frame>" }
}
```

Operations tối thiểu:

- `hello` / capability negotiation;
- `health` / heartbeat;
- `warmup`;
- `embed`;
- `cancel`;
- `shutdown` / `shutdown_ack`.

Python worker bind/connect endpoint chỉ trên localhost hoặc IPC namespace riêng. Rust sinh per-worker
nonce và truyền qua inherited environment/argument. Worker không đọc endpoint từ global config.

## 7. Hai data path: inline và artifact

### Inline path

Dùng ZeroMQ multipart cho control và payload nhỏ. Đây là default vì batch embedding hiện tại thường chỉ
vài trăm KiB.

Đề xuất threshold ban đầu: `4 MiB`, configurable sau benchmark.

### Artifact path

Khi input/output vượt threshold:

```json
{
  "kind": "artifact",
  "artifact_id": "job-uuid-output",
  "format": "f32le-v1",
  "size": 24000000,
  "sha256": "...",
  "rows": 6000,
  "columns": 1024
}
```

Quy tắc:

- Rust truyền `artifact_id`, không nhận arbitrary path từ Python;
- tất cả artifact nằm dưới một spool root được canonicalize;
- writer ghi `.part`, flush, rồi atomic rename;
- reader kiểm tra size, shape và checksum trước khi consume;
- mỗi artifact có owner request, created time và TTL;
- request success/cancel/error đều trigger cleanup;
- startup janitor xóa artifact orphan quá TTL;
- spool có quota tổng và backpressure;
- không dùng Python pickle.

Artifact file là IPC tạm thời, khác với SQLite/JSONL/`.npy` persistent store.

## 8. Rust/Python responsibility boundary

| Rust sở hữu | Python sở hữu |
|---|---|
| MCP/tools adapter | Tokenizer/model load |
| hooks adapter | OpenVINO/sentence-transformers inference |
| process/lease/TTL state | Warmup model |
| SQLite/JSONL/status sidecar | Encode batch và trả vector |
| queue, dedup, reconcile | Model-specific pooling/normalization |
| graph/hierarchy/BM25/dense fusion | Không ghi store/index |
| packaging/bootstrap/update | Không spawn subprocess lâu dài |
| logs/metrics/doctor | Worker-local diagnostics |

Python worker phải là stateless service theo nghĩa business: restart không làm mất observation, queue hay
index metadata. Model cache trên disk được phép persistent.

### 8.1 Runtime data layout và ownership

Binary/package không sở hữu runtime data. Trên Windows, root mặc định là `%LOCALAPPDATA%\mmem`; uninstall
hoặc upgrade binary không được xóa memory. Layout logical đề xuất:

```text
%LOCALAPPDATA%\mmem\
├── bin\
│   └── mmem.exe
├── config.toml
├── data\
│   ├── catalog.sqlite3
│   ├── blobs\ab\cd\<sha256>
│   └── projects\<project-id>\
│       ├── memory.sqlite3
│       ├── raw\
│       └── index\
│           ├── current.json
│           └── generation-<n>\
├── models\<model-id>\<revision>\
├── runtime\python\
├── worker\
├── cache\
│   ├── downloads\
│   └── model-compile\
├── run\
│   ├── host.lock
│   └── endpoint.json
└── logs\
```

Spool payload lớn ưu tiên đặt dưới `%TEMP%\mmem-<user-id>\spool`; endpoint discovery và lock nằm ở
`%LOCALAPPDATA%\mmem\run` để có vị trí ổn định. Rust phải xác minh PID/process identity thay vì tin lock
hoặc endpoint file còn sót lại.

| Nhóm | Vai trò | Retention |
|---|---|---|
| `catalog.sqlite3` | project registry, schema/model/index version, migration state | persistent, backup |
| `memory.sqlite3`, raw manifests | observation, links, metadata, ingestion state | authoritative, backup |
| `blobs` | raw payload lớn, content-addressed theo SHA-256 | persistent theo policy |
| `index` | lexical/vector index có thể rebuild | derived, disposable |
| `models`, `runtime`, `worker` | versioned runtime artifacts | tải/cài lại được |
| `cache` | download và OpenVINO compile cache | disposable |
| `run`, spool | IPC state và artifact tạm | TTL/janitor, không backup |
| `logs` | diagnostics có rotation/redaction | disposable theo retention |

`catalog.sqlite3` chỉ giữ registry toàn cục. Mỗi project dùng `memory.sqlite3` riêng để mở/đóng on demand,
export/delete độc lập và giới hạn contention. Text observation nhỏ có thể nằm trực tiếp trong SQLite;
payload lớn hơn threshold cấu hình (khởi điểm `256 KiB`) đi vào content-addressed blob store và SQLite chỉ
giữ hash, MIME type, size, compression và timestamps.

Index là dữ liệu dẫn xuất, không phải source of truth. Mỗi lần build ghi vào generation mới bằng `.part`,
flush, checksum rồi atomic rename; chỉ sau đó mới atomic-swap `current.json`. Manifest của generation phải
chứa schema version, source database sequence, embedding model/revision, dimension/dtype và checksums.
Crash giữa build để lại generation chưa ready cho startup janitor dọn, không làm hỏng index đang phục vụ.

Dense vector storage nên dùng file/mmap hoặc index engine có demand paging thay vì luôn copy toàn bộ vào Rust
heap. Float32 1024 chiều tốn 4096 byte/vector trước overhead: khoảng 391 MiB cho 100.000 vector và 3,81 GiB
cho một triệu vector. Metrics phải tách private RSS, mapped resident pages và reclaimable OS file cache.

Root resolution theo thứ tự:

```text
--home <path>
→ MMEM_HOME
→ portable marker cạnh binary
→ OS default
```

OS defaults: Windows `%LOCALAPPDATA%\mmem`; Linux tách `$XDG_DATA_HOME/mmem` và
`$XDG_CACHE_HOME/mmem`; macOS dùng `~/Library/Application Support/mmem`. Không ghi runtime data vào npm,
Cargo hay Codex plugin directory. Project-local mode chỉ bật khi user chọn rõ ràng.

CLI lifecycle tối thiểu gồm `mmem paths`, `mmem doctor`, `mmem rebuild-index`, `mmem gc` và `mmem purge`.
Chỉ `purge` được phép xóa authoritative data và phải yêu cầu xác nhận explicit; uninstall chỉ xóa package.

## 9. Store và retrieval compatibility

Migration đầu tiên giữ nguyên:

- project/session layout;
- SQLite tables và `unit_status` sidecar;
- JSONL trace format;
- observation IDs;
- curation semantics (`active`, `superseded`, `invalid`);
- MCP response text/JIT curation instructions;
- dense vector shape và normalization.

Port retrieval theo golden tests, không theo code translation đơn thuần. Python implementation hiện tại là
oracle cho:

- BM25 scores/order;
- dense cosine scores/order;
- dual-view routing/fusion;
- graph/hierarchy expansion;
- superseded chain resolution;
- token-budget formatting.

Không đổi ranking và runtime architecture trong cùng một migration unit.

## 10. Codex integration

### 10.1 MCP là interface bắt buộc

Alpha cài trực tiếp vào `~/.codex/config.toml`:

```toml
[mcp_servers.mmem]
command = "mmem"
args = ["mcp", "--stdio"]
startup_timeout_sec = 10
tool_timeout_sec = 120
```

Giữ nguyên tool registry hiện tại. Rust MCP server phải đảm bảo:

- deterministic `tools/list`;
- schema root `type: object`;
- lỗi trả MCP `isError`, không crash process;
- stdout chỉ chứa MCP protocol;
- model không load trong `initialize` hoặc `tools/list`;
- server `instructions` chứa hướng dẫn cross-tool ngắn, 512 ký tự đầu tự đủ nghĩa.

OpenAI Docs xác nhận Codex hỗ trợ local STDIO command và Streamable HTTP URL; Desktop, CLI và IDE dùng
chung MCP config: <https://learn.chatgpt.com/docs/extend/mcp>.

### 10.2 Hooks là opt-in auto-ingest

Hooks không thay thế MCP. Chúng capture lifecycle events và gọi:

```text
Codex hook stdin JSON → mmem hook <event> → Rust host append + enqueue → exit 0
```

Default hook set đề xuất:

- `UserPromptSubmit`: user prompt;
- `PostToolUse`: selected tool result với truncation/filter;
- `Stop`: turn boundary và flush hint;
- `SessionEnd`: release session metadata.

Không bật toàn bộ event mặc định. `PreToolUse`/`PermissionRequest` chỉ thêm khi có policy use case riêng.

Hook requirements:

- fail-open;
- không model inference;
- append/forward hard timeout nhỏ;
- idempotency key theo session/turn/event/content hash;
- giới hạn content và redaction trước persistence;
- hook thay đổi phải được user review/trust bằng `/hooks`.

OpenAI Docs mô tả hook discovery ở `hooks.json`/`config.toml`, plugin-bundled hooks và trust-by-hash:
<https://learn.chatgpt.com/docs/hooks>.

### 10.3 Plugin là lớp phân phối

Plugin public/beta có cấu trúc:

```text
mmem-codex-plugin/
├── .codex-plugin/
│   └── plugin.json
├── .mcp.json
├── hooks/
│   └── hooks.json
└── skills/
    └── mmem-memory/
        └── SKILL.md
```

- `.mcp.json` đăng ký Rust stdio command;
- `hooks/hooks.json` cung cấp opt-in auto-ingest;
- skill mô tả recall/save/curation workflow;
- plugin manifest cung cấp stable identity/version.

Plugin không thay thế native binary/model runtime installer. Nó wiring capability vào Codex. OpenAI plugin
packages có thể chứa `.mcp.json`, skills và lifecycle hooks, và marketplace source có thể trỏ đến npm:
<https://developers.openai.com/plugins/build/plugins>.

ChatGPT và Codex dùng universal plugin directory, nhưng local model/hook capability có thể Codex-only.
Không quảng bá ChatGPT web support cho tới khi có remote MCP architecture riêng.

## 11. Packaging và installation

### 11.1 Distribution packages

```text
@mmem/cli
├── optional @mmem/win32-x64
├── optional @mmem/linux-x64
└── optional @mmem/darwin-arm64

@mmem/codex-plugin
└── plugin manifest + MCP/hooks/skill wiring
```

`@mmem/cli` chỉ dùng npm làm kênh phân phối. Entrypoint phải gọi native Rust binary trực tiếp, không dùng
Node script làm MCP runtime.

Install UX mục tiêu:

```powershell
npm install -g @mmem/cli
mmem init --codex
```

`mmem init --codex`:

1. kiểm tra native binary/runtime;
2. hiển thị MCP config diff và xin xác nhận;
3. cho user chọn bật hooks;
4. hướng dẫn review hook trust;
5. chạy `mmem doctor`;
6. không start model.

### 11.2 Private Python runtime và model pack

```text
%LOCALAPPDATA%/mmem/
├── bin/mmem.exe
├── runtime/python/
├── worker/
├── models/
├── cache/
├── run/
├── data/
├── logs/
└── manifest.json
```

- không resolve `python` từ PATH;
- private runtime chạy isolated, không user site packages;
- worker dependencies pin bằng lock/manifest;
- Rust tải runtime/model lazy và xác minh checksum/signature;
- model process không chạy trong install/postinstall;
- offline full bundle là release artifact riêng;
- data/cache tách khỏi binary để update/rollback không mất memory.
- package uninstall không xóa `data/`; destructive cleanup chỉ qua `mmem purge` có xác nhận.

Pre-converted OpenVINO IR model pack được ưu tiên. Tự export model ở first run chỉ là dev/fallback path vì
cần thêm dependency nặng và làm startup khó dự đoán.

### 11.3 Release channels

1. GitHub alpha artifacts, Windows x64 trước;
2. npm `@mmem/cli` + private/local Codex marketplace;
3. release candidate sau process-lifecycle soak test;
4. Scoop/winget/Homebrew khi binary signing/update ổn định;
5. public plugin submission sau khi local install và hook trust UX được xác nhận.

Mỗi release có SHA-256, SBOM, worker protocol compatibility và model manifest. Windows executable/installer
cần code signing trước distribution rộng.

## 12. Configuration proposal

Tên cuối cùng chưa khóa; defaults để thử nghiệm:

| Setting | Proposed default | Ý nghĩa |
|---|---:|---|
| `model_idle_ttl` | 300 s | idle từ lúc không còn inference in-flight |
| `host_idle_ttl` | 60 s | chỉ tính khi queue empty và không lease |
| `model_start_timeout` | 120 s | gồm import/model load/warmup |
| `model_request_timeout` | 120 s | overridable theo operation |
| `model_shutdown_grace` | 3 s | trước terminate process tree |
| `inline_payload_max` | 4 MiB | lớn hơn dùng artifact |
| `spool_quota` | 1 GiB | tổng artifact tạm |
| `artifact_ttl` | 15 min | janitor cleanup orphan |

TTL phải hỗ trợ disable/pin cho benchmark, nhưng public default không được giữ model vô hạn.

## 13. Failure handling

| Failure | Expected behavior |
|---|---|
| Rust host absent | shim single-flight spawn, poll ready |
| stale locator | verify identity, unlink, respawn |
| model startup fail | host vẫn sống; trả typed model error |
| model native crash | Job Object/process group reap; request fail/retry một lần |
| ZeroMQ timeout | cancel, health probe, restart worker nếu unresponsive |
| queue backlog | durable trace giữ nguyên; stats cảnh báo lag |
| artifact corrupt | checksum/shape reject; không update index |
| host crash sau append | startup reconcile index gap |
| Codex giữ shim | shim hard self-timeout; không có Python descendants |
| incompatible protocol | fail rõ, không silently downgrade |

## 14. Observability và doctor

Structured lifecycle events:

- host spawn/ready/drain/exit;
- lease acquire/release;
- worker spawn/hello/ready/heartbeat/shutdown/kill/exit;
- model identity, protocol version và PID mapping;
- request latency/timeout/cancel;
- queue depth/pending units/last index run;
- spool bytes/artifact count/orphan cleanup;
- process RSS cho host và worker.

`mmem doctor` phải in được:

- installed versions và paths;
- host/worker PID + parent + start time;
- active leases/in-flight requests;
- TTL remaining;
- model/backend/device;
- MCP/plugin/hook registration state;
- stale process/artifact warnings;
- safe `mmem stop` remediation.

Không log prompt/tool content mặc định trong lifecycle telemetry.

## 15. Migration plan

### Phase 0 — Freeze contract và baseline

- snapshot MCP `tools/list` và `tools/call` golden responses;
- snapshot retrieval results trên fixture hiện tại;
- process/RSS baseline sau N Codex turns;
- freeze persistent data schema.

### Phase 1 — Lifecycle proof, không model thật

- Rust host + shim skeleton;
- Python fixed-response worker;
- ZeroMQ `hello`, fixed `embed`, `shutdown`, `cancel`;
- TTL và Windows Job Object tests;
- N turn/process-count acceptance test.

### Phase 2 — Model worker thật

- current OpenVINO/sentence-transformers backend sau ZeroMQ interface;
- inline batching;
- crash/restart/timeout tests;
- vector dimension/normalization parity.

### Phase 3 — Rust MCP và hooks

- Rust MCP server giữ nguyên schemas;
- Rust hook adapter, fail-open + hard timeout;
- Rust host gọi Python model worker nhưng Python daemon/store vẫn có thể làm oracle fallback trong dev.

### Phase 4 — Port store/index/retrieval

- port từng module theo golden tests;
- dual-run compare và explicit feature flag;
- không xóa Python reference implementation trước parity gate.

### Phase 5 — Bulk artifact path

- chỉ thêm sau benchmark chứng minh inline payload là bottleneck;
- spool quota, checksum, cleanup và crash tests.

### Phase 6 — Packaging/plugin/publication

- private Python runtime + lazy model pack;
- npm platform packages;
- `mmem init --codex`;
- local marketplace plugin;
- signed public artifacts.

## 16. Acceptance criteria

### Process/lifecycle

- Sau 50 Codex turns: tối đa một compatible Python model worker.
- Shim count trở về baseline sau connection/hook timeout.
- Sau `model_idle_ttl`: không còn Python worker/descendants.
- Sau `host_idle_ttl`: không còn Rust host khi queue/lease empty.
- Worker crash không làm chết host hoặc hỏng store.
- App shutdown/kill test không để lại orphan process tree.

### Correctness

- MCP tool names/schemas và error envelope không đổi.
- Existing SQLite/JSONL store mở được mà không migrate.
- Observation append vẫn durable trước ACK.
- Startup reconcile phục hồi index gap.
- Retrieval fixtures giữ ranking trong tolerance đã chốt.
- Curation invalid/superseded/reactivate semantics giữ nguyên.

### Packaging

- Clean Windows machine cài được mà không có Python hệ thống.
- `npm install -g @mmem/cli` không tải/start model trong postinstall.
- First model use tải/checksum/cache đúng pack.
- Offline bundle chạy không cần network.
- Update/rollback không xóa data hoặc model cache hợp lệ.

### Codex integration

- `mmem init --codex` tạo config reviewable và idempotent.
- MCP visible trong `/mcp` sau restart.
- Hooks chỉ chạy sau trust và không block turn khi mmem lỗi.
- Plugin install/uninstall không xóa memory data.

## 17. Risks và mitigations

| Risk | Mitigation |
|---|---|
| Big-bang Rust rewrite làm lệch retrieval | port theo golden test, dual-run, từng module |
| ZeroMQ/native DLL làm package khó | POC static/pure-Rust option; validate Windows trước khóa dependency |
| Artifact path tạo file leak | quota + ownership + TTL + startup janitor |
| Python runtime/model bundle quá lớn | lazy model packs + offline artifact riêng |
| Multiple host spawn race | OS lock + bind-first + atomic locator publication |
| Worker restart loop | bounded retry + exponential backoff + circuit breaker |
| Codex plugin install không đủ native runtime | plugin chỉ wiring; CLI/bootstrap sở hữu runtime |
| Hook tạo duplicate/noise | minimal default events + idempotency + filter/redaction |
| Public model redistribution license | verify từng model/dependency; không bundle khi chưa rõ license |
| Rust host trở thành daemon vô hạn | host TTL default + doctor/stop + no startup registration |

## 18. Alternatives considered

### Giữ Python persistent HTTP gateway

Ít thay đổi nhất nhưng vẫn cần bootstrap/manual service và không isolate model crash khỏi store/control plane.
Giữ như compatibility path trong migration, không phải target architecture.

### Không có resident host

Không thể reuse model/queue giữa Codex turns. Mỗi turn phải load Python/model lại; loại bỏ vì mâu thuẫn với
RAM/startup goals.

### Chạy mọi thứ qua ZeroMQ

Không cần thiết. MCP/hook ↔ Rust host phù hợp hơn với local OS IPC. ZeroMQ chỉ nằm ở ranh giới Rust/Python.

### Luôn dùng file cho model payload

Tăng latency, cleanup surface và NTFS churn cho batch nhỏ. Inline-first, artifact-on-threshold là target.

### npm JavaScript wrapper làm runtime

Tạo thêm Node process và đưa dependency lifecycle quay trở lại. npm chỉ phân phối platform-native Rust
binary.

### Plugin là runtime bắt buộc

Không cần thiết cho local development và làm debug khó hơn. Direct MCP config là alpha path; plugin là public
distribution layer.

## 19. Open decisions trước implementation

1. Rust local IPC: named pipe/UDS hay loopback fallback làm primary cross-platform implementation?
2. ZeroMQ Rust implementation: native libzmq static bundle hay pure-Rust implementation sau Windows POC?
3. Message format chính thức: MessagePack multipart hay FlatBuffers/Arrow cho vector payload?
4. TTL defaults có phù hợp laptop 16 GiB và GPU model warmup thực tế không?
5. Dense persistent format giữ `.npy` hoàn toàn hay thêm versioned Rust-native format sau migration?
6. Package Python runtime tối thiểu có cần `torch`/`nncf`, hay release chỉ chứa pre-converted OpenVINO pack?
7. Plugin npm package tách khỏi CLI hay publish chung một package với conditional marketplace metadata?
8. Windows x64 có là platform duy nhất của alpha hay cần Linux x64 ngay từ Phase 1?

Không bắt đầu implementation production trước khi các quyết định trên được review và RFC được chuyển từ
`Proposed` sang `Accepted`.

## 20. References

### Repo

- [Current daemon design](./DAEMON-DESIGN.md)
- [Current Codex MCP integration](./CODEX-MCP.md)
- [Current Codex hooks integration](./CODEX-HOOKS.md)

### OpenAI official documentation

- [Codex MCP](https://learn.chatgpt.com/docs/extend/mcp)
- [Codex hooks](https://learn.chatgpt.com/docs/hooks)
- [Build plugins](https://learn.chatgpt.com/docs/build-plugins)
- [Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)
- [Package plugins and npm marketplaces](https://developers.openai.com/plugins/build/plugins)

### Related lifecycle evidence

- [Codex issue #32797](https://github.com/openai/codex/issues/32797)
- [Codex PR #19753](https://github.com/openai/codex/pull/19753)
- [Community shared-STDIO candidate](https://github.com/mvpereira-git/codex/commit/81111731a1929e7f9282bd2a7a06de2272de3e67)
