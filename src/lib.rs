//! RGW — Reactive Graph Walker. Library crate for integration tests.

pub mod core;
pub mod embed;
pub mod db;
pub mod edge_cache;
mod branching;
mod finite_json;
mod consolidation;
pub mod graph;
pub mod walker;
pub mod diverger;
pub mod llm;
pub mod metrics;
pub mod budget;
pub mod provider;
pub mod openai;
pub mod motor;
pub mod dream;
pub mod metacog;
pub mod episodic;
pub mod friction;
pub mod music;
pub mod tools;
pub mod speech;
pub mod api;
pub mod admission;
pub mod tension;
pub mod seeding;
pub mod evalkit;
pub mod predictor;
pub mod expression;
pub mod reasoning;
pub mod learning;
pub mod sandbox;
pub mod goals;

pub use core::persona_id;
