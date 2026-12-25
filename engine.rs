//! Engine facade. The actual weight loader, tokenizer and CPU/HTP kernels are not
//! reconstructed yet; this layer fixes the contract that Hexora/Nexus will call.

use crate::descriptor::EngineDescriptor;
use crate::pressure::{PressureController, PressureDecision, PressureSample};

#[derive(Clone, Debug)]
pub struct GenerationConfig {
    pub max_tokens: u32,
    pub temperature: f32,
    pub speculative_width: u8,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self { max_tokens: 256, temperature: 0.0, speculative_width: 2 }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub config: GenerationConfig,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenEvent {
    Text(String),
    Finished { tokens: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    BackendNotAttached,
    InvalidRequest(String),
}

pub trait Engine: Send {
    fn descriptor(&self) -> &EngineDescriptor;
    fn pressure(&mut self, sample: PressureSample) -> PressureDecision;
    fn generate(&mut self, request: Request, sink: &mut dyn FnMut(TokenEvent)) -> Result<(), EngineError>;
}

/// Controller-only engine used until a concrete inference backend is attached.
pub struct ControlPlane {
    pub descriptor: EngineDescriptor,
    pub pressure: PressureController,
}

impl ControlPlane {
    pub fn new(descriptor: EngineDescriptor, pressure: PressureController) -> Self {
        Self { descriptor, pressure }
    }
}

impl Engine for ControlPlane {
    fn descriptor(&self) -> &EngineDescriptor { &self.descriptor }
    fn pressure(&mut self, sample: PressureSample) -> PressureDecision { self.pressure.update(sample) }
    fn generate(&mut self, _request: Request, _sink: &mut dyn FnMut(TokenEvent)) -> Result<(), EngineError> {
        Err(EngineError::BackendNotAttached)
    }
}
