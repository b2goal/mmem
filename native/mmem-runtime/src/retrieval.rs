//! Graph/NER-free retrieval semantics shared by the native store.
//!
//! This module deliberately ports the Python query-profile, hierarchy and
//! calibration path without importing the graph substrate.  The hierarchy is
//! built from the resident trace snapshot, so its freshness follows the same
//! generation/signature boundary as BM25 and dense retrieval.

use crate::store::TraceUnit;
use chrono::{DateTime, FixedOffset};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

const WINDOW_TURNS: usize = 3;
const EPISODE_GAP_MINUTES: i64 = 30;

#[derive(Debug, Clone, Serialize)]
pub struct QueryProfile {
    pub subject: String,
    pub keywords: Vec<String>,
    pub answer_type: String,
    pub temporal_cues: Vec<String>,
    pub boundary: String,
    pub quoted: Vec<String>,
    pub identifiers: Vec<String>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct TurnNode {
    pub id: String,
    pub session_id: String,
    pub positions: Vec<usize>,
    pub timestamp: String,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct WindowNode {
    pub id: String,
    pub session_id: String,
    pub turn_ids: Vec<String>,
    pub positions: Vec<usize>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct EpisodeNode {
    pub id: String,
    pub session_id: String,
    pub turn_ids: Vec<String>,
    pub positions: Vec<usize>,
    pub started_at: String,
    pub ended_at: String,
}

#[derive(Debug, Clone, Default, Serialize, serde::Deserialize)]
pub struct Hierarchy {
    pub turns: Vec<TurnNode>,
    pub windows: Vec<WindowNode>,
    pub episodes: Vec<EpisodeNode>,
    pub local_spans: HashMap<String, Vec<usize>>,
    pub(crate) turn_by_position: HashMap<usize, String>,
}

#[derive(Debug, Clone)]
pub struct ScopedRetrieval {
    pub scores: Vec<f32>,
    pub hierarchy_scores: Vec<f32>,
    pub route: String,
    pub profile: QueryProfile,
    pub hierarchy: HierarchyStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct HierarchyStats {
    pub turns: usize,
    pub windows: usize,
    pub episodes: usize,
    pub local_spans: usize,
}

impl From<&Hierarchy> for HierarchyStats {
    fn from(value: &Hierarchy) -> Self {
        Self {
            turns: value.turns.len(),
            windows: value.windows.len(),
            episodes: value.episodes.len(),
            local_spans: value.local_spans.len(),
        }
    }
}

pub fn build_query_profile(query: &str) -> QueryProfile {
    let keywords = tokenize_query(query);
    let quoted = extract_quoted(query);
    let temporal_cues = extract_temporal_cues(query);
    let lowered = query.to_lowercase();
    let answer_type = if ["when", "date", "time", "timestamp"]
        .iter()
        .any(|word| lowered.split_whitespace().any(|token| token == *word))
    {
        "temporal"
    } else if lowered.contains("how many")
        || lowered.contains("count")
        || lowered.contains("number")
    {
        "number"
    } else if lowered.contains("which file")
        || lowered.contains("path")
        || lowered.contains("directory")
    {
        "path"
    } else {
        "text"
    };

    let mut subject = quoted
        .first()
        .cloned()
        .or_else(|| keywords.first().cloned())
        .unwrap_or_default();
    if ["what", "when", "where", "who", "why", "how"]
        .iter()
        .any(|word| lowered.split_whitespace().any(|token| token == *word))
        && keywords.len() > 1
    {
        subject = keywords
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
    }

    QueryProfile {
        subject,
        keywords,
        answer_type: answer_type.to_owned(),
        temporal_cues,
        boundary: String::new(),
        quoted,
        identifiers: extract_identifiers(query),
    }
}

pub fn route_query(profile: &QueryProfile) -> &'static str {
    const RELATIONAL: [&str; 10] = [
        "graph",
        "entity",
        "relation",
        "across",
        "connect",
        "between",
        "multi",
        "hop",
        "pagerank",
        "distributed",
    ];
    const LOCAL: [&str; 10] = [
        "recent",
        "last",
        "session",
        "turn",
        "local",
        "nearby",
        "before",
        "after",
        "timestamp",
        "when",
    ];
    let relational = profile
        .keywords
        .iter()
        .filter(|keyword| RELATIONAL.contains(&keyword.as_str()))
        .count();
    let mut local = profile
        .keywords
        .iter()
        .filter(|keyword| LOCAL.contains(&keyword.as_str()))
        .count();
    if !profile.temporal_cues.is_empty() {
        local += 1;
    }
    if profile.answer_type == "temporal" || profile.answer_type == "number" {
        local += 1;
    }
    if profile
        .keywords
        .iter()
        .any(|keyword| ["brainstorm", "architecture", "decisions"].contains(&keyword.as_str()))
    {
        local += 2;
    }
    if profile.keywords.iter().any(|keyword| keyword == "one")
        && profile.keywords.iter().any(|keyword| keyword == "by")
    {
        local += 1;
    }
    if local > relational {
        "local"
    } else {
        "relational"
    }
}

pub fn build_hierarchy(units: &[TraceUnit]) -> Hierarchy {
    let mut ordered: Vec<usize> = (0..units.len()).collect();
    ordered.sort_by(|left, right| compare_unit_order(&units[*left], &units[*right]));

    let mut by_session: BTreeMap<String, Vec<TurnNode>> = BTreeMap::new();
    for position in ordered {
        let unit = &units[position];
        let turns = by_session.entry(unit.session_id.clone()).or_default();
        if unit.hook_type == "user_prompt" || turns.is_empty() {
            let id = format!("turn:{}:{}", unit.session_id, turns.len());
            turns.push(TurnNode {
                id,
                session_id: unit.session_id.clone(),
                positions: vec![position],
                timestamp: unit.timestamp.clone(),
            });
        } else if let Some(turn) = turns.last_mut() {
            turn.positions.push(position);
        }
    }

    let mut hierarchy = Hierarchy::default();
    for (session_id, turns) in by_session {
        for (chunk_index, chunk) in turns.chunks(WINDOW_TURNS).enumerate() {
            hierarchy.windows.push(WindowNode {
                id: format!("window:{session_id}:{chunk_index}"),
                session_id: session_id.clone(),
                turn_ids: chunk.iter().map(|turn| turn.id.clone()).collect(),
                positions: chunk
                    .iter()
                    .flat_map(|turn| turn.positions.iter().copied())
                    .collect(),
            });
        }

        let mut current: Option<EpisodeNode> = None;
        let mut episode_index = 0;
        for turn in &turns {
            let split = current.as_ref().is_some_and(|episode| {
                timestamp_gap_minutes(&episode.ended_at, &turn.timestamp)
                    .is_some_and(|minutes| minutes > EPISODE_GAP_MINUTES)
            });
            if split {
                if let Some(episode) = current.take() {
                    hierarchy.episodes.push(episode);
                }
                episode_index += 1;
            }
            if let Some(episode) = current.as_mut() {
                episode.turn_ids.push(turn.id.clone());
                episode.positions.extend(turn.positions.iter().copied());
                episode.ended_at = turn.timestamp.clone();
            } else {
                current = Some(EpisodeNode {
                    id: format!("episode:{session_id}:{episode_index}"),
                    session_id: session_id.clone(),
                    turn_ids: vec![turn.id.clone()],
                    positions: turn.positions.clone(),
                    started_at: turn.timestamp.clone(),
                    ended_at: turn.timestamp.clone(),
                });
            }
        }
        if let Some(episode) = current {
            hierarchy.episodes.push(episode);
        }

        for (index, turn) in turns.iter().enumerate() {
            let start = index.saturating_sub(1);
            let end = (index + 2).min(turns.len());
            hierarchy.local_spans.insert(
                turn.id.clone(),
                turns[start..end]
                    .iter()
                    .flat_map(|neighbor| neighbor.positions.iter().copied())
                    .collect(),
            );
        }
        hierarchy.turns.extend(turns);
    }

    hierarchy.turn_by_position = hierarchy
        .turns
        .iter()
        .flat_map(|turn| {
            turn.positions
                .iter()
                .copied()
                .map(|position| (position, turn.id.clone()))
                .collect::<Vec<_>>()
        })
        .collect();
    hierarchy
}

pub fn scoped_retrieval(
    query: &str,
    units: &[TraceUnit],
    hierarchy: &Hierarchy,
    lexical_seed: &[f32],
    combined_seed: &[f32],
    limit: usize,
    include_invalid: bool,
    include_meta: bool,
) -> ScopedRetrieval {
    scoped_retrieval_with_candidates(
        query,
        units,
        hierarchy,
        lexical_seed,
        combined_seed,
        limit,
        include_invalid,
        include_meta,
        None,
    )
}

pub fn scoped_retrieval_with_candidates(
    query: &str,
    units: &[TraceUnit],
    hierarchy: &Hierarchy,
    lexical_seed: &[f32],
    combined_seed: &[f32],
    limit: usize,
    include_invalid: bool,
    include_meta: bool,
    candidate_positions: Option<&HashSet<usize>>,
) -> ScopedRetrieval {
    let profile = build_query_profile(query);
    let route = route_query(&profile).to_owned();
    let eligible = |position: usize| {
        candidate_positions.is_none_or(|candidates| candidates.contains(&position))
            && units.get(position).is_some_and(|unit| {
                (include_invalid || unit.status == "active")
                    && (include_meta || !is_meta_observation(&unit.content))
            })
    };
    let hierarchy_scores = score_hierarchy(
        &profile,
        hierarchy,
        units,
        combined_seed,
        &eligible,
        candidate_positions,
    );
    let combined_norm = normalize_scores(combined_seed, &eligible);
    let hierarchy_norm = normalize_scores(&hierarchy_scores, &eligible);
    let primary_rho = env_f32("MMEM_RHO", 0.3);
    let view_fused = if route == "local" {
        fuse_scores(&hierarchy_norm, &combined_norm, primary_rho)
    } else {
        fuse_scores(&combined_norm, &hierarchy_norm, primary_rho)
    };
    let lexical_rho = if route == "local" {
        env_f32("MMEM_LEXICAL_RHO_LOCAL", 0.72)
    } else {
        env_f32("MMEM_LEXICAL_RHO_RELATIONAL", 0.55)
    };
    let mut scores = fuse_scores(&combined_norm, &view_fused, lexical_rho);

    let strong_floor = !profile.identifiers.is_empty();
    if strong_floor {
        apply_bm25_floor(&mut scores, lexical_seed, units, limit, &eligible);
    }
    let mut closed = scores.clone();
    apply_local_span_closure(
        &mut closed,
        hierarchy,
        units,
        limit.min(5),
        env_f32("MMEM_SPAN_FACTOR", 0.25),
        &eligible,
    );
    if strong_floor {
        apply_bm25_floor(&mut closed, lexical_seed, units, limit, &eligible);
    }
    apply_lexical_tiebreak(&mut closed, lexical_seed, &eligible);
    let mut filtered = filter_and_rank(closed, &profile, units, &eligible);
    if env_bool("MMEM_EVIDENCE_WEIGHT", false) {
        for (position, score) in filtered.iter_mut().enumerate() {
            if let Some(weight) = units
                .get(position)
                .and_then(|unit| unit.metadata.get("weight"))
                .and_then(|value| value.as_f64())
            {
                *score *= weight as f32;
            }
        }
    }
    ScopedRetrieval {
        scores: filtered,
        hierarchy_scores,
        route,
        profile,
        hierarchy: hierarchy.into(),
    }
}

fn score_hierarchy(
    profile: &QueryProfile,
    hierarchy: &Hierarchy,
    units: &[TraceUnit],
    lexical_seed: &[f32],
    eligible: &impl Fn(usize) -> bool,
    candidate_positions: Option<&HashSet<usize>>,
) -> Vec<f32> {
    let mut scores: Vec<f32> = vec![0.0_f32; units.len()];
    let mut turn_to_episode = HashMap::new();
    for episode in &hierarchy.episodes {
        for turn_id in &episode.turn_ids {
            turn_to_episode.insert(turn_id.as_str(), episode.id.as_str());
        }
    }
    let mut turn_to_window = HashMap::new();
    for window in &hierarchy.windows {
        for turn_id in &window.turn_ids {
            turn_to_window.insert(turn_id.as_str(), window.id.as_str());
        }
    }

    let mut episode_scores = HashMap::new();
    for episode in &hierarchy.episodes {
        if candidate_positions.is_some()
            && !episode.positions.iter().any(|position| eligible(*position))
        {
            continue;
        }
        let blob = text_blob(&episode.positions, units, eligible);
        let mut score = keyword_coverage(&profile.keywords, &blob);
        if !profile.subject.is_empty()
            && blob
                .to_lowercase()
                .contains(&profile.subject.to_lowercase())
        {
            score += 0.2;
        }
        episode_scores.insert(episode.id.as_str(), score);
    }

    let mut window_scores = HashMap::new();
    for window in &hierarchy.windows {
        if candidate_positions.is_some()
            && !window.positions.iter().any(|position| eligible(*position))
        {
            continue;
        }
        let blob = text_blob(&window.positions, units, eligible);
        let parent = window
            .turn_ids
            .iter()
            .filter_map(|turn_id| turn_to_episode.get(turn_id.as_str()))
            .filter_map(|episode_id| episode_scores.get(episode_id))
            .copied()
            .fold(0.0, f32::max);
        window_scores.insert(
            window.id.as_str(),
            0.6 * parent + 0.4 * keyword_coverage(&profile.keywords, &blob),
        );
    }

    for turn in &hierarchy.turns {
        if candidate_positions.is_some()
            && !turn.positions.iter().any(|position| eligible(*position))
            && !hierarchy
                .local_spans
                .get(&turn.id)
                .into_iter()
                .flatten()
                .any(|position| eligible(*position))
        {
            continue;
        }
        let blob = text_blob(&turn.positions, units, eligible);
        let parent_window = turn_to_window
            .get(turn.id.as_str())
            .and_then(|window_id| window_scores.get(window_id))
            .copied()
            .unwrap_or(0.0);
        let mut turn_score = 0.5 * parent_window + 0.5 * keyword_coverage(&profile.keywords, &blob);
        if profile.answer_type == "temporal" {
            turn_score += hierarchy_temporal_bonus(profile, &turn.timestamp);
        }
        for position in &turn.positions {
            if !eligible(*position) {
                continue;
            }
            let mut unit_score =
                turn_score + lexical_seed.get(*position).copied().unwrap_or(0.0) * 0.25;
            unit_score += hierarchy_temporal_bonus(profile, &units[*position].timestamp);
            scores[*position] = scores[*position].max(unit_score);
        }
        for position in hierarchy.local_spans.get(&turn.id).into_iter().flatten() {
            if eligible(*position) {
                scores[*position] = scores[*position].max(turn_score * 0.85);
            }
        }
    }
    scores
}

fn filter_and_rank(
    scores: Vec<f32>,
    profile: &QueryProfile,
    units: &[TraceUnit],
    eligible: &impl Fn(usize) -> bool,
) -> Vec<f32> {
    let date_cues: Vec<&String> = profile
        .temporal_cues
        .iter()
        .filter(|cue| is_date_only(cue))
        .collect();
    let temporal_filter = env_bool("MMEM_TEMPORAL_FILTER", true);
    let subject_bonus = env_f32("MMEM_SUBJECT_BONUS", 0.05);
    let answer_bonus = env_f32("MMEM_ANSWER_BONUS", 0.03);
    let temporal_bonus = env_f32("MMEM_TEMPORAL_BONUS", 0.05);
    let temporal_text = profile.temporal_cues.join(" ").to_lowercase();
    scores
        .into_iter()
        .enumerate()
        .map(|(position, mut score)| {
            if score <= 0.0 || !eligible(position) {
                return 0.0;
            }
            if temporal_filter && !date_cues.is_empty() {
                if let Some(unit_date) = parse_unit_date(&units[position].timestamp) {
                    if !date_cues.iter().any(|cue| unit_date == cue.as_str()) {
                        return 0.0;
                    }
                }
            }
            let content = units[position].content.to_lowercase();
            if !profile.subject.is_empty() && content.contains(&profile.subject.to_lowercase()) {
                score += subject_bonus;
            }
            match profile.answer_type.as_str() {
                "number" if content.chars().any(|ch| ch.is_ascii_digit()) => score += answer_bonus,
                "path" if contains_path(&content) => score += answer_bonus,
                "temporal"
                    if !temporal_text.is_empty()
                        && units[position]
                            .timestamp
                            .to_lowercase()
                            .contains(&temporal_text) =>
                {
                    score += temporal_bonus;
                }
                _ => {}
            }
            score
        })
        .collect()
}

fn apply_local_span_closure(
    scores: &mut [f32],
    hierarchy: &Hierarchy,
    units: &[TraceUnit],
    top_k: usize,
    factor: f32,
    eligible: &impl Fn(usize) -> bool,
) {
    let mut ranked: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter_map(|(position, score)| (*score > 0.0).then_some(position))
        .collect();
    ranked.sort_by(|left, right| compare_positions(*left, *right, scores, units));
    for position in ranked.into_iter().take(top_k) {
        let Some(turn_id) = hierarchy.turn_by_position.get(&position) else {
            continue;
        };
        let score = scores[position] * factor;
        for related in hierarchy.local_spans.get(turn_id).into_iter().flatten() {
            if eligible(*related) {
                scores[*related] = scores[*related].max(score);
            }
        }
    }
}

fn apply_bm25_floor(
    scores: &mut [f32],
    lexical: &[f32],
    units: &[TraceUnit],
    limit: usize,
    eligible: &impl Fn(usize) -> bool,
) {
    if limit == 0 {
        return;
    }
    let mut ranked: Vec<usize> = lexical
        .iter()
        .enumerate()
        .filter_map(|(position, score)| (*score > 0.0 && eligible(position)).then_some(position))
        .collect();
    ranked.sort_by(|left, right| compare_positions(*left, *right, lexical, units));
    ranked.truncate(limit);
    let max_score = scores
        .iter()
        .copied()
        .filter(|score| *score > 0.0)
        .fold(1.0, f32::max);
    let max_lex = ranked
        .iter()
        .map(|position| lexical[*position])
        .fold(0.0, f32::max)
        .max(1.0);
    for position in ranked {
        let target = max_score * (lexical[position] / max_lex) * 0.97;
        scores[position] = scores[position].max(target);
    }
}

fn apply_lexical_tiebreak(scores: &mut [f32], lexical: &[f32], eligible: &impl Fn(usize) -> bool) {
    let max_lex = lexical
        .iter()
        .copied()
        .filter(|score| *score > 0.0)
        .fold(0.0, f32::max);
    if max_lex <= 0.0 {
        return;
    }
    for (position, score) in lexical.iter().enumerate() {
        if *score > 0.0 && eligible(position) {
            scores[position] += (*score / max_lex) * 1e-5;
        }
    }
}

fn normalize_scores(scores: &[f32], eligible: &impl Fn(usize) -> bool) -> Vec<f32> {
    let mut output = vec![0.0; scores.len()];
    let positive: Vec<f32> = scores
        .iter()
        .enumerate()
        .filter_map(|(position, score)| (*score > 0.0 && eligible(position)).then_some(*score))
        .collect();
    let Some(minimum) = positive.iter().copied().reduce(f32::min) else {
        return output;
    };
    let maximum = positive.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for (position, score) in scores.iter().enumerate() {
        if *score <= 0.0 || !eligible(position) {
            continue;
        }
        output[position] = if maximum <= minimum {
            1.0
        } else {
            (*score - minimum) / (maximum - minimum)
        };
    }
    output
}

fn fuse_scores(primary: &[f32], secondary: &[f32], rho: f32) -> Vec<f32> {
    primary
        .iter()
        .zip(secondary.iter())
        .map(|(left, right)| rho * left + (1.0 - rho) * right)
        .collect()
}

fn text_blob(
    positions: &[usize],
    units: &[TraceUnit],
    eligible: &impl Fn(usize) -> bool,
) -> String {
    positions
        .iter()
        .filter(|position| eligible(**position))
        .filter_map(|position| units.get(*position).map(|unit| unit.content.as_str()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn keyword_coverage(keywords: &[String], text: &str) -> f32 {
    if keywords.is_empty() {
        return 0.0;
    }
    let lowered = text.to_lowercase();
    keywords
        .iter()
        .filter(|keyword| lowered.contains(keyword.as_str()))
        .count() as f32
        / keywords.len() as f32
}

fn hierarchy_temporal_bonus(profile: &QueryProfile, timestamp: &str) -> f32 {
    if profile.temporal_cues.is_empty() {
        return 0.0;
    }
    if profile
        .temporal_cues
        .iter()
        .any(|cue| timestamp.contains(cue))
    {
        0.35
    } else {
        0.0
    }
}

fn compare_positions(left: usize, right: usize, scores: &[f32], units: &[TraceUnit]) -> Ordering {
    scores[right]
        .total_cmp(&scores[left])
        .then_with(|| units[left].id.cmp(&units[right].id))
}

fn compare_unit_order(left: &TraceUnit, right: &TraceUnit) -> Ordering {
    left.session_id
        .cmp(&right.session_id)
        .then_with(|| left.seq.unwrap_or(0).cmp(&right.seq.unwrap_or(0)))
        .then_with(|| left.timestamp.cmp(&right.timestamp))
        .then_with(|| left.id.cmp(&right.id))
}

fn timestamp_gap_minutes(left: &str, right: &str) -> Option<i64> {
    let left = parse_timestamp(left)?;
    let right = parse_timestamp(right)?;
    Some((right - left).num_minutes())
}

fn parse_timestamp(value: &str) -> Option<DateTime<FixedOffset>> {
    DateTime::parse_from_rfc3339(value)
        .or_else(|_| DateTime::parse_from_str(value, "%Y-%m-%d %H:%M:%S%:z"))
        .ok()
}

fn parse_unit_date(value: &str) -> Option<String> {
    parse_timestamp(value).map(|timestamp| timestamp.date_naive().to_string())
}

fn is_date_only(value: &str) -> bool {
    value.len() == 10
        && value.as_bytes()[4] == b'-'
        && value.as_bytes()[7] == b'-'
        && value[..4].chars().all(|ch| ch.is_ascii_digit())
        && value[5..7].chars().all(|ch| ch.is_ascii_digit())
        && value[8..].chars().all(|ch| ch.is_ascii_digit())
}

fn extract_temporal_cues(query: &str) -> Vec<String> {
    let bytes = query.as_bytes();
    let mut cues = Vec::new();
    for start in 0..bytes.len() {
        if start > 0 && bytes[start - 1].is_ascii_digit() {
            continue;
        }
        let iso = start + 10 <= bytes.len()
            && bytes[start..start + 10]
                .iter()
                .enumerate()
                .all(|(offset, byte)| {
                    if offset == 4 || offset == 7 {
                        *byte == b'-'
                    } else {
                        byte.is_ascii_digit()
                    }
                });
        let slash = (1..=2).find_map(|day_len| {
            (1..=2).find_map(|month_len| {
                let end = start + day_len + 1 + month_len + 1 + 4;
                if end > bytes.len()
                    || bytes[start + day_len] != b'/'
                    || bytes[start + day_len + 1 + month_len] != b'/'
                    || !bytes[start..start + day_len].iter().all(u8::is_ascii_digit)
                    || !bytes[start + day_len + 1..start + day_len + 1 + month_len]
                        .iter()
                        .all(u8::is_ascii_digit)
                    || !bytes[start + day_len + 2 + month_len..end]
                        .iter()
                        .all(u8::is_ascii_digit)
                {
                    return None;
                }
                Some(end)
            })
        });
        if !iso && slash.is_none() {
            continue;
        }
        let mut end = if iso {
            start + 10
        } else {
            slash.expect("validated slash date")
        };
        if iso && end < bytes.len() && (bytes[end] == b'T' || bytes[end] == b' ') {
            end += 1;
            while end < bytes.len()
                && (bytes[end].is_ascii_digit() || matches!(bytes[end], b':' | b'.'))
            {
                end += 1;
            }
        }
        let cue = query[start..end].to_owned();
        if !cues.contains(&cue) {
            cues.push(cue);
        }
    }
    cues
}

fn extract_quoted(query: &str) -> Vec<String> {
    let chars: Vec<char> = query.chars().collect();
    let mut quoted = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        let quote = chars[index];
        if quote != '\'' && quote != '"' {
            index += 1;
            continue;
        }
        let start = index + 1;
        if let Some(end_offset) = chars[start..].iter().position(|ch| *ch == quote) {
            let end = start + end_offset;
            if (2..=80).contains(&(end - start)) {
                let value = chars[start..end].iter().collect::<String>();
                if !value.trim().is_empty() {
                    quoted.push(value.trim().to_owned());
                }
            }
            index = end + 1;
        } else {
            break;
        }
    }
    quoted
}

fn extract_identifiers(query: &str) -> Vec<String> {
    let mut identifiers = Vec::new();
    for raw in query.split_whitespace() {
        let token =
            raw.trim_matches(|ch: char| !ch.is_ascii_alphanumeric() && !"_./-".contains(ch));
        if token.is_empty() {
            continue;
        }
        let snake = token.contains('_') && token.split('_').all(|part| !part.is_empty());
        let file = [".py", ".ts", ".tsx", ".js", ".json", ".md"]
            .iter()
            .any(|suffix| token.ends_with(suffix));
        let upper = token.len() >= 2
            && token
                .chars()
                .filter(|ch| ch.is_ascii_alphanumeric())
                .all(|ch| !ch.is_ascii_lowercase());
        let camel = token
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_uppercase())
            && token.chars().skip(1).any(|ch| ch.is_ascii_uppercase())
            && token.chars().any(|ch| ch.is_ascii_lowercase());
        if (snake || file || upper || camel) && !identifiers.iter().any(|item| item == token) {
            identifiers.push(token.to_owned());
        }
    }
    identifiers
}

pub fn tokenize_query(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn is_meta_observation(content: &str) -> bool {
    let Some(rest) = content.strip_prefix('[') else {
        return false;
    };
    let Some((tool, suffix)) = rest.split_once(']') else {
        return false;
    };
    !tool.is_empty()
        && tool
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        && (suffix.starts_with(" args=") || suffix.starts_with(" FAILED args="))
}

fn contains_path(content: &str) -> bool {
    let chars: Vec<char> = content.chars().collect();
    chars.iter().enumerate().any(|(index, ch)| {
        (*ch == '/' || *ch == '\\')
            && chars
                .get(index + 1)
                .is_some_and(|next| next.is_ascii_alphanumeric() || *next == '.' || *next == '_')
    })
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite())
        .unwrap_or(default)
}

fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref() {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn unit(
        id: &str,
        session: &str,
        seq: i64,
        timestamp: &str,
        hook_type: &str,
        content: &str,
    ) -> TraceUnit {
        TraceUnit {
            id: id.to_owned(),
            session_id: session.to_owned(),
            project: "demo".to_owned(),
            timestamp: timestamp.to_owned(),
            content: content.to_owned(),
            hook_type: hook_type.to_owned(),
            source_type: "observation".to_owned(),
            metadata: json!({}),
            seq: Some(seq),
            status: "active".to_owned(),
            superseded_by: None,
            invalidated_reason: None,
        }
    }

    #[test]
    fn query_profile_matches_python_shape() {
        let profile = build_query_profile("When was \"OpenVINO\" added in src/main.py?");
        assert_eq!(profile.answer_type, "temporal");
        assert_eq!(profile.quoted, vec!["OpenVINO"]);
        assert_eq!(profile.temporal_cues, Vec::<String>::new());
        assert!(profile.identifiers.contains(&"src/main.py".to_owned()));
        assert_eq!(route_query(&profile), "local");

        let slash_date = build_query_profile("what changed on 8/19/2026?");
        assert_eq!(slash_date.temporal_cues, vec!["8/19/2026"]);
    }

    #[test]
    fn hierarchy_groups_turns_windows_episodes_and_local_spans() {
        let units = vec![
            unit("u1", "s", 0, "2026-01-01T00:00:00Z", "user_prompt", "alpha"),
            unit(
                "u2",
                "s",
                1,
                "2026-01-01T00:01:00Z",
                "assistant_response",
                "beta",
            ),
            unit("u3", "s", 2, "2026-01-01T00:02:00Z", "user_prompt", "gamma"),
            unit("u4", "s", 3, "2026-01-01T01:00:00Z", "user_prompt", "delta"),
        ];
        let hierarchy = build_hierarchy(&units);
        assert_eq!(hierarchy.turns.len(), 3);
        assert_eq!(hierarchy.windows.len(), 1);
        assert_eq!(hierarchy.episodes.len(), 2);
        assert_eq!(hierarchy.local_spans.len(), 3);

        let mut two_sessions = units.clone();
        two_sessions.push(unit(
            "u5",
            "t",
            0,
            "2026-01-01T00:00:00Z",
            "user_prompt",
            "epsilon",
        ));
        let two = build_hierarchy(&two_sessions);
        assert!(two.windows.iter().any(|window| window.id == "window:t:0"));
        assert!(two
            .episodes
            .iter()
            .any(|episode| episode.id == "episode:t:0"));
    }

    #[test]
    fn temporal_filter_and_span_closure_are_deterministic() {
        let units = vec![
            unit("u1", "s", 0, "2026-01-01T00:00:00Z", "user_prompt", "alpha"),
            unit(
                "u2",
                "s",
                1,
                "2026-01-01T00:01:00Z",
                "assistant_response",
                "answer",
            ),
            unit("u3", "s", 2, "2026-01-02T00:01:00Z", "user_prompt", "other"),
        ];
        let hierarchy = build_hierarchy(&units);
        let result = scoped_retrieval(
            "When alpha 2026-01-01",
            &units,
            &hierarchy,
            &[2.0, 1.0, 0.0],
            &[1.0, 0.5, 0.0],
            2,
            false,
            false,
        );
        assert_eq!(result.route, "local");
        assert!(result.scores[0] > 0.0);
        assert!(result.scores[1] > 0.0);
        assert_eq!(result.scores[2], 0.0);
    }

    #[test]
    fn broad_tool_envelopes_are_hidden_from_scoped_results() {
        let units = vec![
            unit(
                "noise",
                "s",
                0,
                "2026-01-01T00:00:00Z",
                "post_tool_use",
                "[apply_patch] args={\"query\":\"alpha\"}",
            ),
            unit(
                "real",
                "s",
                1,
                "2026-01-01T00:01:00Z",
                "assistant_response",
                "alpha answer",
            ),
        ];
        let hierarchy = build_hierarchy(&units);
        let result = scoped_retrieval(
            "alpha",
            &units,
            &hierarchy,
            &[1.0, 1.0],
            &[1.0, 1.0],
            2,
            false,
            false,
        );
        assert_eq!(result.scores[0], 0.0);
        assert!(result.scores[1] > 0.0);
    }
}
