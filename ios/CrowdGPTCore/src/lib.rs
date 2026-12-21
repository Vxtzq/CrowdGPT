//! crowdgpt-burn, the Rust CrowdGPT client, as a static library for the iPadOS app.
//!
//! The modules are crowdgpt_burn/src's own files, compiled here unchanged, so the app
//! trains, talks to the coordinator and uploads exactly as `crowdgpt-burn run` does.
//! Only [`ffi`] is new: the C functions the Swift app calls.

// The command-line parts (login prompts, bench, dump) are compiled but unused here.
#![allow(dead_code)]

#[path = "../../../crowdgpt_burn/src/account.rs"]
mod account;
#[path = "../../../crowdgpt_burn/src/bench.rs"]
mod bench;
#[path = "../../../crowdgpt_burn/src/client.rs"]
mod client;
#[path = "../../../crowdgpt_burn/src/coordinator.rs"]
mod coordinator;
#[path = "../../../crowdgpt_burn/src/dashboard.rs"]
mod dashboard;
#[path = "../../../crowdgpt_burn/src/data.rs"]
mod data;
#[path = "../../../crowdgpt_burn/src/devices.rs"]
mod devices;
#[path = "../../../crowdgpt_burn/src/dump.rs"]
mod dump;
#[path = "../../../crowdgpt_burn/src/engram.rs"]
mod engram;
#[cfg(test)]
#[path = "../../../crowdgpt_burn/src/fake.rs"]
mod fake;
#[path = "../../../crowdgpt_burn/src/flat.rs"]
mod flat;
#[path = "../../../crowdgpt_burn/src/head.rs"]
mod head;
#[path = "../../../crowdgpt_burn/src/heartbeat.rs"]
mod heartbeat;
#[path = "../../../crowdgpt_burn/src/memory.rs"]
mod memory;
#[path = "../../../crowdgpt_burn/src/model.rs"]
mod model;
#[path = "../../../crowdgpt_burn/src/net.rs"]
mod net;
#[path = "../../../crowdgpt_burn/src/placement.rs"]
mod placement;
#[path = "../../../crowdgpt_burn/src/spk2.rs"]
mod spk2;
#[path = "../../../crowdgpt_burn/src/state.rs"]
mod state;
#[path = "../../../crowdgpt_burn/src/submit.rs"]
mod submit;
#[path = "../../../crowdgpt_burn/src/task.rs"]
mod task;
#[path = "../../../crowdgpt_burn/src/upload.rs"]
mod upload;
#[path = "../../../crowdgpt_burn/src/view.rs"]
mod view;
#[path = "../../../crowdgpt_burn/src/weights.rs"]
mod weights;

pub mod ffi;
