//! Own a worker process tree without making the host an OS service.
//!
//! Windows uses a Job Object with KILL_ON_JOB_CLOSE.  The host keeps the job
//! handle alive for exactly as long as the Python worker is alive, so a killed
//! host cannot leave an OpenVINO descendant behind.  Other platforms keep the
//! same API and rely on the normal child reaper; this keeps the lifecycle
//! protocol portable while the alpha target remains Windows-first.

use std::process::Child;

pub struct ProcessOwner {
    #[cfg(windows)]
    job: windows_sys::Win32::Foundation::HANDLE,
}

impl ProcessOwner {
    pub fn attach(child: &Child) -> Result<Self, String> {
        #[cfg(windows)]
        {
            use std::mem::{size_of, zeroed};
            use std::os::windows::io::AsRawHandle;
            use std::ptr::null_mut;
            use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
            use windows_sys::Win32::System::JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
                SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            };

            // SAFETY: CreateJobObjectW accepts a null name/security descriptor
            // and returns an owned kernel handle on success.
            let job = unsafe { CreateJobObjectW(null_mut(), null_mut()) };
            if job.is_null() {
                return Err(last_os_error("CreateJobObjectW"));
            }

            // SAFETY: the structure is initialized before passing its pointer
            // and the API only reads the documented structure size.
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let set_ok = unsafe {
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    &mut limits as *mut _ as *mut _,
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if set_ok == 0 {
                unsafe { CloseHandle(job) };
                return Err(last_os_error("SetInformationJobObject"));
            }

            let process = child.as_raw_handle() as HANDLE;
            // SAFETY: Child owns a live process handle for the duration of
            // this call; assigning it transfers no ownership of that handle.
            if unsafe { AssignProcessToJobObject(job, process) } == 0 {
                unsafe { CloseHandle(job) };
                return Err(last_os_error("AssignProcessToJobObject"));
            }
            return Ok(Self { job });
        }

        #[cfg(not(windows))]
        {
            let _ = child;
            Ok(Self {})
        }
    }

    pub fn resume(child: &Child) -> Result<(), String> {
        #[cfg(windows)]
        {
            use std::mem::{size_of, zeroed};
            use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
            use windows_sys::Win32::System::Diagnostics::ToolHelp::{
                CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD,
                THREADENTRY32,
            };
            use windows_sys::Win32::System::Threading::{
                OpenThread, ResumeThread, THREAD_SUSPEND_RESUME,
            };

            // The process is created suspended. Assigning its job before this
            // call closes the only window in which a model descendant can
            // escape the kill-on-close job.
            let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
            if snapshot == INVALID_HANDLE_VALUE {
                return Err(last_os_error("CreateToolhelp32Snapshot"));
            }
            let mut entry: THREADENTRY32 = unsafe { zeroed() };
            entry.dwSize = size_of::<THREADENTRY32>() as u32;
            let mut found = false;
            let mut result = unsafe { Thread32First(snapshot, &mut entry) };
            while result != 0 {
                if entry.th32OwnerProcessID == child.id() {
                    let thread =
                        unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID) };
                    if !thread.is_null() {
                        let resumed = unsafe { ResumeThread(thread) };
                        unsafe { CloseHandle(thread) };
                        if resumed == u32::MAX {
                            unsafe { CloseHandle(snapshot) };
                            return Err(last_os_error("ResumeThread"));
                        }
                        found = true;
                    }
                }
                result = unsafe { Thread32Next(snapshot, &mut entry) };
            }
            unsafe { CloseHandle(snapshot) };
            if !found {
                return Err("no suspended worker thread found".to_owned());
            }
            return Ok(());
        }

        #[cfg(not(windows))]
        {
            let _ = child;
            Ok(())
        }
    }
}

#[cfg(windows)]
impl Drop for ProcessOwner {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        // SAFETY: `job` was returned by CreateJobObjectW and is closed once.
        unsafe { CloseHandle(self.job) };
    }
}

#[cfg(windows)]
fn last_os_error(operation: &str) -> String {
    format!("{operation} failed: {}", std::io::Error::last_os_error())
}
