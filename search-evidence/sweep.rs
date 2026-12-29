//! Standalone comparison harness. Copy into lamport-core/src/bin in disposable trees.
//! Includes the three search benchmark topologies; see benches/search.rs.
use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{SplitSpace, Stages, TtftLimit};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::engine::{Engine, EngineLaunch, LaunchOptions};
use lamport_core::machine::{Machine, NumFormat, TopologyLevel};
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::plan::{PlanIr, Provenance, Workload};
use lamport_core::profile::EngineTarget;
use lamport_core::units::{BytesPerS, Nanos};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::path::Path;

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut number = 0;
    for (model, machine, nodes) in [
        ("llama-3.2-1b", "rtx4090x4", 1),
        ("qwen3-0.6b-base", "rtx-pro-6000-maxq-x2-pcie", 1),
        ("qwen3-8b", "l40sx8-pcie", 1),
        ("gemma-2-9b", "a100x8-nvlink", 1),
        ("llama-3.1-8b", "h100x8-nvlink", 1),
        ("bloom-560m", "rtx4090x4", 1),
        ("olmo-2-0425-1b-instruct", "mi300x8-xgmi", 1),
        ("mistral-7b-v0.1", "h100x8-pcie", 1),
        ("qwen3-30b-a3b", "h100x8-nvlink", 1),
        ("llama-3.1-405b", "rtx4090x4", 1),
        ("llama-3.1-405b", "h100x8-nvlink", 8),
        ("llama-3.1-405b", "sn40l-16", 4),
        ("kimi-k2", "h100x8-nvlink", 128),
    ] {
        let path = root.join("models").join(model).join("config.json");
        let spec = ModelSpec::from_hf_config_path(&path).unwrap();
        let inv = Inventory::from_spec(&spec);
        let engines = [Engine::Vllm, Engine::Sglang].map(|e| {
            EngineTarget::new(
                e,
                &spec,
                CheckpointFacts::from_hf_config_path(&path).unwrap(),
            )
        });
        let mut m = Machine::load(root.join(format!("machines/{machine}.yaml")))
            .unwrap()
            .machine;
        if nodes > 1 {
            m.device_count *= nodes;
            m.topology.push(TopologyLevel {
                level: "cluster".into(),
                devices: nodes,
                bytes_per_s: BytesPerS(50e9),
                hop_ns: Nanos(5000.0),
                shared: false,
                link_bytes_per_s: None,
                source: None,
            });
        }
        let cm = CostModel::new(&inv, &m, Calib::default());
        let plan = Plan {
            weight_format: if model == "kimi-k2" {
                NumFormat::Fp8
            } else {
                NumFormat::Bf16
            },
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        for mode in [Mode::Hal, Mode::Engine] {
            // Keep large distributed controls bounded and match the scored HAL shape.
            if nodes > 1 && mode == Mode::Engine {
                continue;
            }
            for (n, len) in [(1, 128), (7, 555), (16, 2048), (64, 4096), (256, 4096)] {
                let state = State {
                    contexts: (0..n)
                        .map(|i| f64::from(if n == 7 { len + i * 47 } else { len }))
                        .collect(),
                    ..State::default()
                };
                let provenance = Provenance {
                    lamport_version: lamport_core::VERSION.into(),
                    machine: machine.into(),
                    model: model.into(),
                    calibration: "uncalibrated".into(),
                    machine_sha256: "test".into(),
                    config_sha256: "test".into(),
                    engine: None,
                    split_space: None,
                    bound: None,
                    workload: Workload {
                        concurrency: n,
                        mean_context: state.contexts.iter().sum::<f64>() / f64::from(n),
                        tpot_target_s: None,
                        file_sha256: None,
                    },
                };
                use Stages::{Even, Exact, Rebalanced};
                for (stages, prune, band, limit) in [
                    (Rebalanced, true, 0.1, None),
                    (Rebalanced, true, 0.0, None),
                    (Rebalanced, true, 0.4, None),
                    (Rebalanced, true, 1e-8, None),
                    (Rebalanced, true, 0.1, Some(0.0)),
                    (Rebalanced, true, 0.1, Some(0.25)),
                    (Rebalanced, false, 0.1, None),
                    (Even, true, 0.1, None),
                    (Exact, true, 0.1, None),
                ] {
                    if stages == Exact && (inv.layers.len() > 24 || m.device_count > 4 || n != 7) {
                        continue;
                    }
                    if (!prune || limit.is_some()) && (n > 16 || inv.layers.len() > 40) {
                        continue;
                    }
                    let space = SplitSpace {
                        groups: vec![1, 2, 4],
                        stages,
                        ..SplitSpace::new(m.device_count)
                    };
                    let ttft = limit.map(|target_s| TtftLimit {
                        target_s,
                        prompt_tokens: 512,
                        images: 0.0,
                    });
                    let result = cm.search_within(&plan, &state, &space, mode, prune, band, ttft);
                    // Derived Debug includes counters, full placements, step, objective, MIP gap,
                    // ordered ties and errors. Also compare both engines' launches for every plan.
                    let mut data = format!("{result:?}");
                    let mut tag = "error";
                    let mut count = 0;
                    if let Ok(r) = &result {
                        tag = if r.best.is_some() { "best" } else { "empty" };
                        count = r.ties.len();
                        for item in r.best.iter().chain(&r.ties) {
                            let ir = PlanIr::build(&cm, &item.plan, &item.step, provenance.clone())
                                .unwrap();
                            for target in &engines {
                                let launch = EngineLaunch::build(
                                    &cm,
                                    &item.plan,
                                    &ir,
                                    target,
                                    &LaunchOptions::default(),
                                )
                                .unwrap();
                                write!(data, "\n{launch:?}").unwrap();
                            }
                        }
                    }
                    println!(
                        "{number} {model} {machine} {nodes} {n} {len} {mode:?} {stages:?} {prune} {band} {limit:?} {tag} {count} {}",
                        hex::encode(Sha256::digest(data))
                    );
                    number += 1;
                }
            }
        }
    }
}
