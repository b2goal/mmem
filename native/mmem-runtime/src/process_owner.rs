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
