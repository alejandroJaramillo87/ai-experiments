/*
 * tracing_spans — phase 2 acceptance (harness side): a Chrome trace that
 * loads as JSON with the documented span names present. The trace tests build the layer the way
 * main.rs does, filter included, so the level `--trace-level` selects is
 * shown to reach the file: the interior spans at the default, none of them
 * at info.
 */

use runtime::model::cpu::CpuModel;
use runtime::session::Session;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::{Layer, SubscriberExt};
use tracing_subscriber::registry::Registry;

/// The span names a Chrome trace carries after a real two-layer load and
/// sync, written through the same builder and filter
/// main.rs installs for `--trace-level <level>`.
fn chrome_trace_names(level: LevelFilter) -> Vec<String> {
    let dir = tempfile::tempdir().unwrap();
    let trace_path = dir.path().join("trace.json");
    {
        let (layer, guard) = tracing_chrome::ChromeLayerBuilder::new()
            .file(&trace_path)
            .include_args(true)
            .build();
        let subscriber = Registry::default().with(layer.with_filter(level));
        tracing::subscriber::with_default(subscriber, || {
            let tiny =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/tiny-gemma4");
            let (model, _) = CpuModel::load(&tiny, false).unwrap();
            let mut real = Session::new(Box::new(model), 64).unwrap();
            real.sync(&[1, 2, 3]).unwrap();
        });
        drop(guard); // flushes the trace file
    }
    let text = std::fs::read_to_string(&trace_path).unwrap();
    let events: serde_json::Value = serde_json::from_str(&text).unwrap();
    let events = events.as_array().expect("chrome trace is a JSON array");
    events
        .iter()
        .filter_map(|e| e.get("name").and_then(|n| n.as_str()))
        .map(str::to_string)
        .collect()
}

#[test]
fn chrome_trace_of_a_run_loads_as_json_with_the_schema_names() {
    // DEBUG is the default `--trace-level`.
    let names = chrome_trace_names(LevelFilter::DEBUG);
    let has = |n: &str| names.iter().any(|x| x == n);
    assert!(has("session.sync"), "{names:?}");
    assert!(has("model.forward"), "{names:?}");
    assert!(has("model.load"), "{names:?}");
    assert!(has("model.layer"), "{names:?}");
    assert!(has("model.layer.attn"), "{names:?}");
    assert!(has("model.lm_head"), "{names:?}");
    assert!(
        !has("kernel.matmul"),
        "kernels are TRACE, above the default: {names:?}"
    );
}

#[test]
fn an_info_trace_carries_no_layer_spans() {
    let names = chrome_trace_names(LevelFilter::INFO);
    let has = |n: &str| names.iter().any(|x| x == n);
    assert!(has("session.sync"), "{names:?}");
    assert!(has("model.forward"), "{names:?}");
    assert!(has("model.load"), "{names:?}");
    assert!(!has("model.layer"), "{names:?}");
    assert!(!has("model.prelude"), "{names:?}");
    assert!(!has("checkpoint.read"), "{names:?}");
    assert!(!has("kernel.matmul"), "{names:?}");
}
