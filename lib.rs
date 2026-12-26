//! Rust inference engine for ToRc/Hexora. GGUF and HTP interoperability uses
//! published formats; historical adaptations and limits are recorded in docs/provenance-runtime.md.

mod adaptive_q4;
mod expert_trace;
pub mod attention;
pub mod cache;
pub mod descriptor;
pub mod engine;
pub mod experts;
pub mod graph;
pub mod gguf;
pub mod infer;
pub mod lookahead;
pub mod pin;
pub mod pool;
pub mod prof;
pub mod mmap;
pub mod moe;
pub mod npu;
pub mod planner;
pub mod ple;
pub mod pressure;
pub mod quant;
pub mod qweights;
pub mod qwen4;
pub mod qwen4_model;
pub mod ssm;
pub mod tokenizer;

pub use cache::{CacheCounters, ExpertCache, PrefetchPlan, TransitionTable};
pub use descriptor::{Backend, EngineDescriptor};
pub use engine::{ControlPlane, Engine, EngineError, GenerationConfig, Request, TokenEvent};
pub use experts::ExpertLayer;
pub use moe::{moe_block, MoeResult};
pub use gguf::{Gguf, TensorInfo, Value};
pub use infer::{CpuEngine, Model, ModelConfig, Session};
pub use graph::{GraphBatch, GraphCache, OpDesc, OpKind, schedule};
pub use planner::{DraftPlanner, PlannerCosts};
pub use pressure::{PressureConfig, PressureController, PressureDecision, PressureLevel, PressureSample};
pub use quant::{dequantize, row_dot, type_name, type_spec};
pub use qwen4::{hc_combine_one, hc_mix_one, moe_top_k, LayoutReport, Qwen4Config};
pub use ssm::{delta_rule_step, ssm_step, SsmState};
pub use qwen4_model::{Qwen4Engine, Qwen4Model};
pub use qweights::WeightStore;
pub use tokenizer::Tokenizer;




