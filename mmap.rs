//! Read-only memory mapping for model files (plain std + OS FFI, no crates).
//! On a 33 GB Qwen4 install this lets tensors be read lazily: only touched
//! pages occupy RAM, and expert files can be mapped independently.

use std::fs::File;
use std::io;
use std::path::Path;

pub struct MappedFile {
    ptr: *const u8,
    len: usize,
    _file: File,
    #[cfg(windows)]
    mapping: *mut core::ffi::c_void,
}

// The mapping is immutable for its whole lifetime.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "empty file"));
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            type Handle = *mut core::ffi::c_void;
            #[link(name = "kernel32")]
            extern "system" {
                fn CreateFileMappingW(hFile: Handle, lpFileMappingAttributes: *mut core::ffi::c_void,
                    flProtect: u32, dwMaximumSizeHigh: u32, dwMaximumSizeLow: u32, lpName: *const u16) -> Handle;
                fn MapViewOfFile(hFileMappingObject: Handle, dwDesiredAccess: u32,
                    dwFileOffsetHigh: u32, dwFileOffsetLow: u32, dwNumberOfBytesToMap: usize) -> *mut core::ffi::c_void;
                fn UnmapViewOfFile(lpBaseAddress: *const core::ffi::c_void) -> i32;
                fn CloseHandle(hObject: Handle) -> i32;
            }
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;
            let h = file.as_raw_handle() as Handle;
            let mapping = unsafe { CreateFileMappingW(h, std::ptr::null_mut(), PAGE_READONLY, 0, 0, std::ptr::null()) };
            if mapping.is_null() { return Err(io::Error::last_os_error()); }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) } as *const u8;
            if ptr.is_null() {
                let e = io::Error::last_os_error();
                unsafe { CloseHandle(mapping); }
                return Err(e);
            }
            Ok(Self { ptr, len, _file: file, mapping })
        }
        #[cfg(not(windows))]
        {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn mmap(addr: *mut core::ffi::c_void, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut core::ffi::c_void;
            }
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
            if p as isize == -1 { return Err(io::Error::last_os_error()); }
            Ok(Self { ptr: p as *const u8, len, _file: file })
        }
    }

    pub fn len(&self) -> usize { self.len }
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr/len come from a live read-only mapping owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn slice(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        if end > self.len { None } else { Some(&self.as_slice()[start..end]) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn UnmapViewOfFile(lpBaseAddress: *const core::ffi::c_void) -> i32;
                fn CloseHandle(hObject: *mut core::ffi::c_void) -> i32;
            }
            unsafe {
                UnmapViewOfFile(self.ptr as *const core::ffi::c_void);
                CloseHandle(self.mapping);
            }
        }
        #[cfg(not(windows))]
        {
            extern "C" {
                fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
            }
            unsafe { munmap(self.ptr as *mut core::ffi::c_void, self.len); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn maps_and_drops_file_inside_project() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("mmap_test_{}.bin", std::process::id()));
        File::create(&p).unwrap().write_all(b"hello-moteur").unwrap();
        let m = MappedFile::open(&p).unwrap();
        assert_eq!(m.len(), 12);
        assert_eq!(m.slice(0, 5), Some(&b"hello"[..]));
        assert_eq!(m.slice(10, 5), None);
        drop(m);
        let _ = std::fs::remove_file(&p);
    }
}
