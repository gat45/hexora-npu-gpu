//! Stable model/backend/quantization identity used to isolate tuning and caches.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Htp,
    Gpu,
    Hybrid,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineDescriptor {
    pub model_id: String,
    pub architecture: String,
    pub quantization: String,
    pub backend: Backend,
    pub context_tokens: u32,
}

impl EngineDescriptor {
    /// Stable key: changing model, quantization, backend or context invalidates
    /// learned planner/cache state.
    pub fn identity_key(&self) -> String {
        format!(
            "{}|{}|{}|{:?}|{}",
            self.model_id, self.architecture, self.quantization, self.backend, self.context_tokens
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identity_changes_with_backend_or_quant() {
        let a = EngineDescriptor {
            model_id: "m".into(), architecture: "qwen4exp".into(),
            quantization: "q4_0".into(), backend: Backend::Cpu, context_tokens: 4096,
        };
        let mut b = a.clone();
        assert_eq!(a.identity_key(), b.identity_key());
        b.backend = Backend::Htp;
        assert_ne!(a.identity_key(), b.identity_key());
        b.backend = Backend::Cpu;
        b.quantization = "q2_k".into();
        assert_ne!(a.identity_key(), b.identity_key());
    }
}
