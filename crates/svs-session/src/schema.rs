//! JSON Schema of every API type (`svs api-schema`, §10.1; MCP tool input schemas, §14.2).

use schemars::{JsonSchema, SchemaGenerator};
use serde_json::{Map, Value};

fn add<T: JsonSchema>(gen_: &mut SchemaGenerator, out: &mut Map<String, Value>) {
    let schema = gen_.subschema_for::<T>();
    out.insert(T::schema_name().into_owned(), schema.to_value());
}

/// `{"title", "types": {name: schema}, "$defs": {...}}` for every request, response, state
/// and event type. Deterministic (sorted maps), so `docs/api-schema.json` can be diffed.
pub fn api_schema() -> Value {
    use crate::*;
    let mut gen_ = SchemaGenerator::default();
    let mut types = Map::new();
    add::<ViewState>(&mut gen_, &mut types);
    add::<Snapshot>(&mut gen_, &mut types);
    add::<Command>(&mut gen_, &mut types);
    add::<CommandBatch>(&mut gen_, &mut types);
    add::<CommandsRequest>(&mut gen_, &mut types);
    add::<CommandsResponse>(&mut gen_, &mut types);
    add::<Applied>(&mut gen_, &mut types);
    add::<SavedView>(&mut gen_, &mut types);
    add::<StateResponse>(&mut gen_, &mut types);
    add::<Status>(&mut gen_, &mut types);
    add::<Event>(&mut gen_, &mut types);
    add::<HealthResponse>(&mut gen_, &mut types);
    add::<InfoResponse>(&mut gen_, &mut types);
    add::<WaitQuery>(&mut gen_, &mut types);
    add::<WaitResponse>(&mut gen_, &mut types);
    add::<ProjectResponse>(&mut gen_, &mut types);
    add::<PickRequest>(&mut gen_, &mut types);
    add::<PickResponse>(&mut gen_, &mut types);
    add::<PickHit>(&mut gen_, &mut types);
    add::<MomentRateQuery>(&mut gen_, &mut types);
    add::<MomentRate>(&mut gen_, &mut types);
    add::<RuptureResponse>(&mut gen_, &mut types);
    add::<RuptureSlipResponse>(&mut gen_, &mut types);
    add::<SliceImageQuery>(&mut gen_, &mut types);
    add::<SliceImageJson>(&mut gen_, &mut types);
    add::<ScreenshotRequest>(&mut gen_, &mut types);
    add::<ScreenshotMeta>(&mut gen_, &mut types);
    add::<ApiErrorBody>(&mut gen_, &mut types);
    add::<DiscoveryFile>(&mut gen_, &mut types);
    let defs: Map<String, Value> = gen_.take_definitions(true).into_iter().collect();
    serde_json::json!({
        "title": "svs agent API (DESIGN.md §13)",
        "svs_view_version": crate::SVS_VIEW_VERSION,
        "types": types,
        "$defs": defs,
    })
}
