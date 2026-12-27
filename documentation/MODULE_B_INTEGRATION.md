# GenEvac Module A → Module B Integration Guide

This document is the primary technical handover specification for the **Module B** team.

---

## 1. Current Integration Status (Read Carefully)

- **Active Reference Pipeline:** Module B integrates with the **React + FastAPI + Gemini Vision** operational application (`backend/app/events/module_b_adapter.py`). Do **not** couple Module B directly to the frozen Phases 1–6 research scripts.
- **Event Generation:** Every completed or `needs_review` window assessment automatically generates a structured `schema_version = "1.0"` JSON event.
- **Current Storage & Delivery:** Events are **generated and stored locally only** in:
  1. SQLite table `events` (`runs/module_a/phase7_react_app/genevac_app.sqlite`)
  2. Individual JSON files in `runs/module_a/phase7_react_app/module_b_outbox/<event_id>.json`
  3. Append-only JSONL stream at `runs/module_a/phase7_react_app/module_b_outbox/outbox.jsonl`
- **Delivery Status:** Every locally generated event currently carries:
  `delivery_status = "Local event generated | Awaiting Module B integration"`
- **Network Transport:** **Pending.** No HTTP webhook, WebSocket push to Module B, or message broker (Kafka/RabbitMQ/Redis) is active yet.

---

## 2. Event Schema (`schema_version = "1.0"`)

Defined in `backend/app/schemas/models.py` and constructed by `backend/app/events/module_b_adapter.py`.

### Field Reference

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `string` | Fixed `"1.0"` |
| `event_id` | `string` | UUID for this event |
| `event_type` | `string` | Currently `"crowd_risk_assessment"` |
| `created_at` | `string` | ISO-8601 UTC timestamp |
| `source` | `object` | `source_type` (`"uploaded_video"`), `source_id` (`video_id`), `source_name` |
| `zone` | `object` | `zone_id`, `roi_type` (`full_frame` \| `polygon` \| `phase6_preset`), `roi_coordinates` (`[[x, y], ...]`) |
| `window` | `object` | `start_seconds`, `end_seconds`, `sampled_timestamps` (float array in seconds) |
| `assessment` | `object` | `status` (`"classified"` \| `"needs_review"` \| `"failed"`), `risk_level` (`"Normal"` \| `"Moderate"` \| `"Dense"` \| `"Risky"` \| `null`), `reason`, `observable_evidence[]`, `temporal_observations[]`, `unobserved_or_unverifiable[]`, `limitations[]` |
| `provenance` | `object` | `provider` (`"Google"`), `model_id` (`"gemini-3.5-flash-lite"`), `assessment_method` (`"vision_llm_demo"`) |
| `signals` | `object` | `person_count`, `crowd_density`, `mean_motion`, `motion_instability` — **all `null` in the current Gemini Vision demo** |

> [!IMPORTANT]
> **`signals` Null Semantics:** `signals` fields are intentionally `null` (not `0`) because the Gemini Vision demonstrator does not run YOLOv8n, CSRNet, or optical flow. Module B consumers must treat `null` as *"signal unavailable"*, never as zero crowd density or zero motion. Note also that `estimated_headcount` is currently persisted on `assessments` and returned by `/api/assessments`, while the `schema_version = "1.0"` Module B event payload preserves `signals.person_count = null` unless the schema is bumped in a future version.

---

## 3. Real Captured Outbox Event Example

Taken verbatim from `runs/module_a/phase7_react_app/module_b_outbox/f9f6bad5-f301-4aed-a53f-d7841111a44b.json`:

```json
{
  "schema_version": "1.0",
  "event_id": "f9f6bad5-f301-4aed-a53f-d7841111a44b",
  "event_type": "crowd_risk_assessment",
  "created_at": "2026-12-06T07:06:56+00:00",
  "source": {
    "source_type": "uploaded_video",
    "source_id": "481aa4a0-44c2-4b7b-b58d-9cf76fa0ac32",
    "source_name": "israel stampede.mp4"
  },
  "zone": {
    "zone_id": "full_frame",
    "roi_type": "full_frame",
    "roi_coordinates": []
  },
  "window": {
    "start_seconds": 0.0,
    "end_seconds": 4.7,
    "sampled_timestamps": [0.467, 1.4, 2.333, 3.3, 4.233]
  },
  "assessment": {
    "status": "classified",
    "risk_level": "Risky",
    "reason": "The crowd fills a narrow sloped passageway to extreme capacity, establishing critical congestion. Independent evidence of dangerous instability is observed through persistent multidirectional turbulence and involuntary body compression against structural walls as individuals struggle against backward surge forces.",
    "observable_evidence": [
      "Dense packing filling the entire width of a confined sloping corridor",
      "Heads and upper bodies tightly compressed together with no discernible walking gaps",
      "Restricted lateral and longitudinal movement within the passageway"
    ],
    "temporal_observations": [
      "Across frames 1 through 5 (t=0.47s to t=4.23s), the crowd remains tightly jammed in the corridor without easing",
      "Continuous struggle and shifting posture are visible among individuals in the mid-to-lower frame section across the video window"
    ],
    "unobserved_or_unverifiable": [
      "Exact foot placement and ground-level stability of individuals at the bottom of the slope",
      "Exact physical pressure measurements in newtons or pascals"
    ],
    "limitations": [
      "Elevated camera angle and vertical corridor perspective make distant individuals harder to distinguish",
      "Low lighting and monochromatic visual quality reduce clarity of facial expressions and minor movements",
      "Trailing/short video segment (< nominal window duration)."
    ]
  },
  "provenance": {
    "provider": "Google",
    "model_id": "gemini-3.5-flash-lite",
    "assessment_method": "vision_llm_demo"
  },
  "signals": {
    "person_count": null,
    "crowd_density": null,
    "mean_motion": null,
    "motion_instability": null
  }
}
```

---

## 4. How Module B Can Consume Events Today

1. **Pull via REST API:**
   - `GET /api/events` (supports `?risk_level=Risky`, `?delivery_status=...`, `?event_type=...`)
   - `GET /api/module-b/outbox` and `GET /api/module-b/outbox/export?fmt=jsonl|json`
2. **Read Local Outbox Files:**
   - Tail `runs/module_a/phase7_react_app/module_b_outbox/outbox.jsonl` or read per-event `<event_id>.json` files.
3. **Future Push Adapter (`backend/app/events/module_b_adapter.py`):**
   - Implement an HTTP `POST` webhook client or message-broker publisher in `module_b_adapter.py` and update `events.delivery_status` only upon confirmed `2xx` / broker ACK.

---

## 5. Pending Integration Decisions (To Be Resolved With Module B Team)

The following items are currently **pending / unknown** in Module A and require agreement with the Module B team before implementing network delivery:

1. **Transport Protocol:** REST webhook (`POST`), WebSocket subscription, or message broker (e.g., Redis Streams / RabbitMQ / MQTT)?
2. **Target Endpoint & Network Topology:** Module B host/port/URL and whether Module A and Module B run on the same host or separate services.
3. **Authentication & Authorization:** Shared API key, HMAC webhook signature, mTLS, or Bearer JWT?
4. **Delivery Semantics & Retries:** At-least-once delivery with `event_id` idempotency, retry backoff, and dead-letter handling?
5. **Trigger Rules:** Should Module B receive all assessments (`Normal`, `Moderate`, `Dense`, `Risky`, `needs_review`), or only elevated alerts (`Dense` / `Risky` / `needs_review`)?
6. **Camera / Zone Spatial Mapping:** How Module A `zone_id` and `source_name` map onto Module B's building/evacuation graph nodes and exits.
7. **Alert Cooldown / Hysteresis:** Whether deduplication or temporal smoothing over overlapping 2.5 s stride windows happens in Module A or Module B.
8. **Optional Headcount Forwarding (`schema_version` bump):** Whether Module B wants `estimated_headcount` / `estimated_headcount_range` included in a future `1.1` event schema.

