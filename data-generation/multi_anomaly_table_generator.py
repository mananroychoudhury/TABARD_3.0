import copy
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent

# Hardcoded paths. Change these three paths before running if you want a different dataset slice.
INPUT_FOLDER = REPO_ROOT / "FetaQA/Stripped/Calculation_Based_Anomaly_FeTaQA"
OUTPUT_TABLE_FOLDER = REPO_ROOT / "generated_multi_anomaly" / "tables"
OUTPUT_GROUND_TRUTH_FOLDER = REPO_ROOT / "generated_multi_anomaly" / "ground_truth"
OUTPUT_STRIPPED_FOLDER = REPO_ROOT / "generated_multi_anomaly" / "stripped_tables"

MODEL_NAME = "gpt-4o"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
OPENAI_BASE_URL = "https://api.openai.com/v1/chat/completions"

MAX_ROWS_PER_CHUNK = 80
TARGET_PERTURBATION_RATIO = 0.25
MIN_PERTURBATION_RATIO_HINT = 0.20
MAX_PERTURBATION_RATIO = 0.30
MAX_RETRIES = 2
REQUEST_TIMEOUT_SECONDS = 180
RANDOM_SEED = 7


ANOMALY_TAXONOMY: dict[str, dict[str, Any]] = {
    "Value": {
        "goal": "Inject numerically or contextually invalid values without changing table structure.",
        "signals": [
            "numeric measures",
            "prices, scores, quantities, salaries, percentages, counts",
            "bounded or non-negative fields",
        ],
        "examples": [
            "negative price or salary",
            "extreme outlier far beyond table context",
            "missing value in a required numeric field",
        ],
        "prompt_guidance": [
            "Prefer semantically meaningful numeric corruption over random noise.",
            "Use anomalies such as impossible negatives, implausible magnitudes, invalid percentages, or missing values in fields that should logically be present.",
            "Make the edited value locally plausible in format but wrong in meaning.",
            "Avoid changing identifiers unless the issue is truly a value anomaly rather than a consistency anomaly.",
        ],
    },
    "Factual": {
        "goal": "Introduce entries that conflict with widely known facts, realistic benchmarks, or domain reality.",
        "signals": [
            "named entities, locations, organizations, jobs, products, records, public facts",
            "semantically meaningful categorical columns",
        ],
        "examples": [
            "Atlantis as a real region",
            "intern earning more than CEO without context",
            "impossible benchmark or world-record style value",
        ],
        "prompt_guidance": [
            "Use contradictions with world knowledge, known benchmarks, realistic ranges, or domain truth.",
            "Good factual anomalies include unrealistic prices, impossible locations, invented entities, or record-breaking claims that exceed known bounds.",
            "Prefer anomalies that a careful analyst would flag using common knowledge or contextual domain sense.",
            "Do not rely on absurd gibberish; keep the corrupted value fluent and deceptively believable.",
        ],
    },
    "Logical": {
        "goal": "Create contradictions within the table's internal logic, constraints, or relationships.",
        "signals": [
            "dependent columns",
            "ordering, hierarchy, role, status, quantity, eligibility, state transitions",
        ],
        "examples": [
            "delivery before order",
            "discount above 100%",
            "child record contradicting parent state",
        ],
        "prompt_guidance": [
            "Break internal table logic, not just realism.",
            "Good logical anomalies include impossible ordering, inconsistent state transitions, impossible role or hierarchy combinations, and mutually incompatible attributes.",
            "Whenever possible, ground the anomaly in dependencies between two or more columns.",
            "The anomaly should feel coherent at first glance but fail under reasoning.",
        ],
    },
    "Temporal": {
        "goal": "Break chronological order, duration validity, or time semantics.",
        "signals": [
            "date, time, year, month, start/end, arrival/departure, deleted_at-like fields",
        ],
        "examples": [
            "finish before start",
            "impossible duration",
            "time formatting or sequencing anomaly",
        ],
        "prompt_guidance": [
            "Use time-aware contradictions such as reversed order, impossible intervals, implausible timestamps, or malformed but still interpretable temporal values.",
            "Good anomalies include finish-before-start, deletion before creation, arrival before departure, unrealistic turnaround times, or sequence violations.",
            "Prefer anomalies that interact with neighboring time columns rather than isolated weird dates.",
            "Keep the temporal format aligned with the table's style unless the anomaly itself is about inconsistent formatting.",
        ],
    },
    "Calculation": {
        "goal": "Corrupt derived values, aggregates, formulas, rates, or arithmetic consistency.",
        "signals": [
            "totals, averages, margins, profits, ratios, scores, computed values",
            "multiple numeric columns with obvious relationships",
        ],
        "examples": [
            "total no longer equals component sum",
            "profit inconsistent with revenue and cost",
            "weighted average or rate corrupted",
        ],
        "prompt_guidance": [
            "Prefer formula-aware corruption over arbitrary numeric edits.",
            "Use incorrect totals, wrong arithmetic, inconsistent averages, broken rates, or derived values that contradict dependent columns.",
            "Good anomalies include miscomputed profit, wrong BMI, incorrect subtotal-to-total relationships, or broken unit conversions.",
            "If the table lacks clear arithmetic structure, avoid forcing this anomaly type.",
        ],
    },
    "Security": {
        "goal": "Create access-control, credential, audit, identity, or permission-related risk signals.",
        "signals": [
            "roles, permissions, account status, auth, user, ip, password, card, token, audit fields",
        ],
        "examples": [
            "suspended user with admin role",
            "plaintext password",
            "missing 2FA or suspicious permission combination",
        ],
        "prompt_guidance": [
            "Only use this type when the table genuinely has security or access semantics.",
            "Good anomalies include suspended accounts retaining admin roles, invalid permission combinations, unmasked credentials, missing audit values, or suspicious account states.",
            "Prefer subtle but dangerous policy violations over random scary-looking strings.",
            "If the table is not about users, systems, permissions, credentials, or sensitive assets, reject this type.",
        ],
    },
    "Normalization": {
        "goal": "Introduce representational and schema-quality issues that make data harder to parse or reason over consistently.",
        "signals": [
            "multi-valued cells",
            "concatenated attributes",
            "composite identifiers",
            "repeating groups, denormalized text blobs",
        ],
        "examples": [
            "Python, Java, SQL in one atomic field",
            "city/state/zip merged into one field",
            "redundant parent info repeated inconsistently",
        ],
        "prompt_guidance": [
            "Focus on representation problems that violate clean schema design.",
            "Good anomalies include repeating groups in one cell, denormalized combined attributes, transitive dependency artifacts, or redundant parent information repeated inconsistently.",
            "The edited value should look like something a messy real-world table might contain.",
            "Avoid using normalization as a catch-all category for any text corruption.",
        ],
    },
    "Consistency": {
        "goal": "Introduce alternate formats, conflicting duplicates, or incompatible encodings for the same concept.",
        "signals": [
            "ids, phone numbers, repeated entities, categorical variants, mixed units and formats",
        ],
        "examples": [
            "NY vs New York",
            "2024-05-23 vs May 23, 2024",
            "same identifier with conflicting attribute formatting",
        ],
        "prompt_guidance": [
            "Create same-concept inconsistencies across rows, formats, units, identifiers, labels, or encodings.",
            "Good anomalies include mixed category labels, unit mismatches, conflicting duplicate records, incompatible date formats, or inconsistent identifier styling.",
            "Prefer inconsistencies that matter for downstream grouping, joining, sorting, or reasoning.",
            "Do not simply create spelling mistakes unless they produce a real consistency issue.",
        ],
    },
}


random.seed(RANDOM_SEED)


@dataclass
class SuitabilityPlan:
    selected_types: list[str]
    rejected_types: dict[str, str]
    type_rationales: dict[str, str]
    type_cell_budgets: dict[str, int]
    target_cell_budget: int
    target_perturbation_ratio: float
    planner_notes: list[str]


def ensure_output_dirs() -> None:
    OUTPUT_TABLE_FOLDER.mkdir(parents=True, exist_ok=True)
    OUTPUT_GROUND_TRUTH_FOLDER.mkdir(parents=True, exist_ok=True)
    OUTPUT_STRIPPED_FOLDER.mkdir(parents=True, exist_ok=True)


def load_table(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON array of row objects.")
    return pd.DataFrame(data)


def value_is_nullish(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    return False


def normalize_jsonable(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def safe_string(value: Any) -> str:
    if value_is_nullish(value):
        return "null"
    return str(normalize_jsonable(value))


def build_table_profile(df: pd.DataFrame) -> dict[str, Any]:
    columns = list(df.columns)
    lower_names = {col: col.lower() for col in columns}
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    object_cols = [c for c in columns if c not in numeric_cols]

    def contains_keywords(col: str, keywords: list[str]) -> bool:
        name = lower_names[col]
        return any(keyword in name for keyword in keywords)

    date_like_cols = [
        c for c in columns
        if contains_keywords(
            c,
            [
                "date", "time", "start", "end", "arrival", "departure", "deadline",
                "year", "month", "week", "quarter", "timestamp", "created", "updated",
                "deleted", "check_in", "check_out",
            ],
        )
    ]
    security_like_cols = [
        c for c in columns
        if contains_keywords(
            c,
            [
                "role", "status", "password", "token", "ip", "auth", "permission",
                "account", "user", "login", "device", "card", "credential", "2fa",
                "privilege", "admin", "security", "access",
            ],
        )
    ]
    id_like_cols = [
        c for c in columns
        if contains_keywords(c, ["id", "identifier", "uuid", "code", "key"])
    ]
    calculation_like_cols = [
        c for c in columns
        if contains_keywords(
            c,
            [
                "total", "sum", "avg", "average", "profit", "loss", "margin",
                "revenue", "cost", "expense", "score", "ratio", "rate", "percent",
                "percentage", "tax", "interest", "balance", "amount", "bmi",
            ],
        )
    ]
    normalization_like_cols = [
        c for c in columns
        if contains_keywords(
            c,
            [
                "skills", "tags", "categories", "full_name", "address", "city_state",
                "combined", "parent", "department_head", "supervisor",
            ],
        )
    ]
    location_like_cols = [
        c for c in columns
        if contains_keywords(
            c,
            ["city", "state", "country", "region", "postal", "zip", "latitude", "longitude", "location"]
        )
    ]

    column_profiles: list[dict[str, Any]] = []
    for col in columns:
        series = df[col]
        non_null = series.dropna()
        sample_values = [normalize_jsonable(v) for v in non_null.head(5).tolist()]
        unique_count = int(non_null.nunique(dropna=True)) if len(non_null) else 0
        column_profiles.append(
            {
                "column_name": col,
                "dtype": str(series.dtype),
                "non_null_count": int(non_null.shape[0]),
                "null_count": int(series.shape[0] - non_null.shape[0]),
                "unique_count": unique_count,
                "sample_values": sample_values,
            }
        )

    total_cells = int(len(df) * len(columns))
    return {
        "row_count": int(len(df)),
        "column_count": int(len(columns)),
        "cell_count": total_cells,
        "columns": columns,
        "numeric_columns": numeric_cols,
        "text_columns": object_cols,
        "date_like_columns": date_like_cols,
        "security_like_columns": security_like_cols,
        "id_like_columns": id_like_cols,
        "calculation_like_columns": calculation_like_cols,
        "normalization_like_columns": normalization_like_cols,
        "location_like_columns": location_like_cols,
        "column_profiles": column_profiles,
    }


def sample_rows_for_prompt(df: pd.DataFrame, max_rows: int = 14) -> list[dict[str, Any]]:
    if len(df) <= max_rows:
        indices = list(range(len(df)))
    else:
        head = list(range(min(5, len(df))))
        tail_start = max(len(df) - 3, 0)
        tail = list(range(tail_start, len(df)))
        middle_pool = [i for i in range(len(df)) if i not in head and i not in tail]
        middle_count = max_rows - len(head) - len(tail)
        random_middle = sorted(random.sample(middle_pool, k=min(middle_count, len(middle_pool))))
        indices = sorted(set(head + random_middle + tail))

    rows = []
    for idx in indices:
        row = {col: normalize_jsonable(df.iloc[idx][col]) for col in df.columns}
        row["_row_index"] = idx
        rows.append(row)
    return rows


def full_rows_for_prompt(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for idx in range(len(df)):
        row = {col: normalize_jsonable(df.iloc[idx][col]) for col in df.columns}
        row["_row_index"] = idx
        rows.append(row)
    return rows


def split_dataframe_into_chunks(df: pd.DataFrame) -> list[tuple[int, int, pd.DataFrame]]:
    chunks: list[tuple[int, int, pd.DataFrame]] = []
    if len(df) <= MAX_ROWS_PER_CHUNK:
        return [(0, len(df), df.copy())]

    start = 0
    while start < len(df):
        end = min(start + MAX_ROWS_PER_CHUNK, len(df))
        chunks.append((start, end, df.iloc[start:end].reset_index(drop=True)))
        start = end
    return chunks


def compute_target_budget(profile: dict[str, Any]) -> int:
    cell_count = max(1, profile["cell_count"])
    return max(1, min(math.ceil(cell_count * TARGET_PERTURBATION_RATIO), math.floor(cell_count * MAX_PERTURBATION_RATIO)))


def get_openai_api_key() -> str:
    api_key = os.environ.get(OPENAI_API_KEY_ENV, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing {OPENAI_API_KEY_ENV}. Export your API key before running this script."
        )
    return api_key


def chat_completion_json(system_prompt: str, user_prompt: str, *, temperature: float = 0.2, max_tokens: int = 4000) -> dict[str, Any]:
    api_key = get_openai_api_key()
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        OPENAI_BASE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenAI API HTTP error {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenAI API connection error: {exc}") from exc

    data = json.loads(raw)
    message = data["choices"][0]["message"]["content"]
    if isinstance(message, list):
        message = "".join(part.get("text", "") for part in message if isinstance(part, dict))
    return json.loads(message)


def build_taxonomy_prompt_block() -> str:
    lines = []
    for name, meta in ANOMALY_TAXONOMY.items():
        lines.append(f"- {name}: {meta['goal']}")
        lines.append(f"  Suitability signals: {', '.join(meta['signals'])}")
        lines.append(f"  Examples: {', '.join(meta['examples'])}")
        lines.append(f"  Generation guidance: {' '.join(meta['prompt_guidance'])}")
        lines.append(
            "  Avoid: random gibberish, punctuation-only edits, whitespace-only edits, or edits that merely look odd without a real semantic violation."
        )
    return "\n".join(lines)


def plan_anomaly_mix(df: pd.DataFrame, table_name: str, profile: dict[str, Any]) -> SuitabilityPlan:
    target_budget = compute_target_budget(profile)
    prompt_payload = {
        "table_title": table_name,
        "table_name": table_name,
        "table_profile": profile,
        "full_table_rows": full_rows_for_prompt(df),
        "sample_rows": sample_rows_for_prompt(df),
        "taxonomy": ANOMALY_TAXONOMY,
        "target_budget": target_budget,
        "target_ratio_window": {
            "preferred_min": MIN_PERTURBATION_RATIO_HINT,
            "preferred_max": MAX_PERTURBATION_RATIO,
        },
    }

    system_prompt = (
        "You are designing a research-grade tabular anomaly generation plan. "
        "Your job is to decide which anomaly families are genuinely suitable for a table, "
        "which are unsuitable, and how many cells should be perturbed per anomaly type. "
        "Prefer semantically meaningful anomalies over arbitrary corruption. "
        "Be strict: reject weakly supported anomaly families instead of forcing coverage."
    )
    user_prompt = f"""
You must decide which anomaly types are suitable for the table and produce a strict planning JSON.
You are given both table title and full table rows. Use both.

Important constraints:
- The final multi-anomaly table should perturb no more than 30% of cells.
- Prefer a target perturbation rate around 20% to 30%, but do not force unsuitable anomalies.
- Security anomalies should only be selected when the table actually supports identity, access, permissions, credentials, audit, or sensitive-data semantics.
- Calculation anomalies should only be selected when there is some real arithmetic, aggregate, rate, or derived-value structure.
- Temporal anomalies should only be selected when there are real time/date semantics.
- Normalization anomalies should be selected only when there are representation/schema-quality issues (multi-valued fields, denormalized composites, repeating groups, dependency artifacts).
- Consistency anomalies should be selected only when there is enough repeated concept structure to make cross-row or cross-format inconsistency meaningful.
- If a type is unsuitable, reject it explicitly with a reason.
- Favor diversity across anomaly types, but never at the cost of realism.
- Select between 2 and 5 anomaly types whenever realistic for this table. If fewer are realistic, return fewer with explicit rejection reasons.
- Assign at least 1 cell to each selected anomaly type.
- Do not select a type just to increase diversity if semantic support is weak.

Return JSON with exactly these top-level keys:
- selected_types: array of anomaly type names
- rejected_types: object mapping anomaly type -> reason
- type_rationales: object mapping selected anomaly type -> short reason
- type_cell_budgets: object mapping selected anomaly type -> integer budget
- target_cell_budget: integer
- target_perturbation_ratio: number
- planner_notes: array of short strings

The sum of type_cell_budgets must be <= target_cell_budget.
The sum of type_cell_budgets should be as close to target_cell_budget as possible without exceeding it.
Keep rationales concrete and table-specific, not generic.

Table payload:
{json.dumps(prompt_payload, indent=2, ensure_ascii=False)}
"""

    for attempt in range(MAX_RETRIES + 1):
        response = chat_completion_json(system_prompt, user_prompt, temperature=0.1, max_tokens=2500)
        try:
            selected = [item for item in response["selected_types"] if item in ANOMALY_TAXONOMY]
            rejected = {k: str(v) for k, v in response["rejected_types"].items() if k in ANOMALY_TAXONOMY}
            type_rationales = {k: str(v) for k, v in response["type_rationales"].items() if k in selected}
            budgets = {k: int(v) for k, v in response["type_cell_budgets"].items() if k in selected}
            target = int(response["target_cell_budget"])
            ratio = float(response["target_perturbation_ratio"])
            notes = [str(x) for x in response.get("planner_notes", [])]

            if not selected:
                raise ValueError("No anomaly types selected.")
            if sum(budgets.values()) > target:
                raise ValueError("Budget overflow in planner output.")
            if target < 1:
                raise ValueError("Target budget must be positive.")

            return SuitabilityPlan(
                selected_types=selected,
                rejected_types=rejected,
                type_rationales=type_rationales,
                type_cell_budgets=budgets,
                target_cell_budget=min(target, compute_target_budget(profile)),
                target_perturbation_ratio=min(max(ratio, 0.0), MAX_PERTURBATION_RATIO),
                planner_notes=notes,
            )
        except Exception:
            if attempt >= MAX_RETRIES:
                break
            time.sleep(1.0)

    fallback_types = []
    if profile["date_like_columns"]:
        fallback_types.append("Temporal")
    if profile["calculation_like_columns"] or (len(profile["numeric_columns"]) >= 2):
        fallback_types.append("Calculation")
    if profile["security_like_columns"]:
        fallback_types.append("Security")
    if profile["numeric_columns"]:
        fallback_types.append("Value")
    if profile["id_like_columns"] or profile["location_like_columns"] or profile["text_columns"]:
        fallback_types.append("Consistency")
    if profile["text_columns"]:
        fallback_types.append("Factual")
        fallback_types.append("Logical")
    if profile["normalization_like_columns"] or profile["id_like_columns"]:
        fallback_types.append("Normalization")

    deduped = []
    for item in fallback_types:
        if item not in deduped:
            deduped.append(item)
    if not deduped:
        deduped = ["Value"]

    budget = compute_target_budget(profile)
    per_type = max(1, budget // len(deduped))
    budgets = {name: per_type for name in deduped}
    while sum(budgets.values()) > budget:
        for key in list(budgets):
            if budgets[key] > 1 and sum(budgets.values()) > budget:
                budgets[key] -= 1

    rejected = {
        name: "Rejected by heuristic fallback because the table profile gave no strong suitability signal."
        for name in ANOMALY_TAXONOMY
        if name not in deduped
    }
    return SuitabilityPlan(
        selected_types=deduped,
        rejected_types=rejected,
        type_rationales={name: "Selected by local heuristic fallback." for name in deduped},
        type_cell_budgets=budgets,
        target_cell_budget=budget,
        target_perturbation_ratio=TARGET_PERTURBATION_RATIO,
        planner_notes=["Planner fallback used because model planning output was invalid."],
    )


def allocate_chunk_budgets(plan: SuitabilityPlan, total_rows: int, chunk_start: int, chunk_end: int) -> dict[str, int]:
    chunk_rows = max(1, chunk_end - chunk_start)
    budgets: dict[str, int] = {}
    for anomaly_type, total_budget in plan.type_cell_budgets.items():
        chunk_budget = math.floor(total_budget * chunk_rows / max(1, total_rows))
        budgets[anomaly_type] = chunk_budget

    if sum(budgets.values()) == 0 and plan.selected_types:
        highest = max(plan.selected_types, key=lambda name: plan.type_cell_budgets.get(name, 0))
        budgets[highest] = 1
    return budgets


def build_generation_prompt(
    original_df: pd.DataFrame,
    chunk_df: pd.DataFrame,
    table_name: str,
    full_profile: dict[str, Any],
    plan: SuitabilityPlan,
    chunk_start: int,
    chunk_end: int,
    chunk_budget_by_type: dict[str, int],
) -> str:
    chunk_budget_total = int(sum(chunk_budget_by_type.values()))
    payload = {
        "table_title": table_name,
        "table_name": table_name,
        "full_table_profile": full_profile,
        "full_table_rows": full_rows_for_prompt(original_df),
        "selected_types": plan.selected_types,
        "rejected_types": plan.rejected_types,
        "type_rationales": plan.type_rationales,
        "planner_notes": plan.planner_notes,
        "chunk_row_offset": chunk_start,
        "chunk_row_range_exclusive": [chunk_start, chunk_end],
        "chunk_budget_total": chunk_budget_total,
        "chunk_budget_by_type": chunk_budget_by_type,
        "chunk_rows": [
            {
                "_row_index": chunk_start + i,
                **{col: normalize_jsonable(chunk_df.iloc[i][col]) for col in chunk_df.columns},
            }
            for i in range(len(chunk_df))
        ],
    }

    family_playbooks = []
    for anomaly_type in plan.selected_types:
        meta = ANOMALY_TAXONOMY[anomaly_type]
        family_playbooks.append(
            {
                "anomaly_type": anomaly_type,
                "goal": meta["goal"],
                "suitability_signals": meta["signals"],
                "good_examples": meta["examples"],
                "prompt_guidance": meta["prompt_guidance"],
            }
        )

    return f"""
Generate a high-quality multi-anomaly edit plan for this chunk of a table.

Your task is not to rewrite the whole table. Your task is to produce a precise edit list.
You are provided:
- table_title
- full_table_rows (entire table for global context)
- chunk_rows (target rows for edits in this request)

Strict requirements:
- Use only anomaly types that are already selected in the plan.
- Respect the chunk budget exactly as an upper bound. Never exceed it.
- Do not edit the same cell more than once.
- Do not add rows or columns.
- Prefer anomalies that are realistic, table-aware, and useful for reasoning benchmarks.
- Avoid trivial noise or random corruption.
- Every edit must be explainable in terms of table semantics.
- If a chosen anomaly type is not actually usable in this chunk, simply use fewer edits of that type.
- Preserve JSON-valid scalar values. Use strings, numbers, booleans, or null only.
- Return only a JSON object.
- Anomalies should be benchmark-quality: subtle, realistic, table-aware, and useful for reasoning, explanation, summarization, code generation, or action-oriented evaluation.
- Do not create childish corruption, random keyboard noise, or obviously fake nonsense unless the anomaly type specifically demands a fabricated factual entity and even then it should still look plausible.
- Do not output markdown code fences.
- Do not output comments.
- Do not output NaN, Infinity, -Infinity, bytes, objects, arrays, or nested JSON in new_value.
- Do not output placeholder strings like "TBD", "N/A" (unless this is itself the anomaly), "unknown", or template text.
- Do not prepend "@@@_" in new_value; marker injection is handled downstream.
- Use global row_index values only (not chunk-local row indexes).
- Use full_table_rows for global reasoning and chunk_rows for where to place edits now.
- Prefer keeping new_value in the same data type family as the original cell unless the anomaly specifically requires a type inconsistency.
- Do not use whitespace-only or punctuation-only changes as anomalies.
- Do not make typo-only edits unless they create a real consistency/normalization issue.

Quality rules by anomaly family:
{build_taxonomy_prompt_block()}

General quality instructions:
- First understand the table globally: what entity each row represents, what each column means, and which columns depend on or constrain each other.
- Use table semantics before editing any cell. If a column meaning is unclear, avoid low-confidence edits there.
- Prefer edits that a strong model should catch by reasoning, not by only noticing unusual formatting.
- Spread edits across meaningful rows and columns when possible, but do not force diversity if the table supports only a narrow set of good anomalies.
- Avoid editing empty or already ambiguous cells when a cleaner target exists.
- When possible, make the anomaly interact with surrounding cells so the explanation can reference a broken dependency or violated expectation.
- Keep untouched cells exactly as they are.
- Do not create more edits than allowed by the chunk budget.
- Favor single-cell edits that induce multi-column reasoning, but you may use multiple cells when the anomaly genuinely requires it.
- The explanation must say why the edited value is anomalous in this table, not just define the anomaly type abstractly.
- The broken_constraint field should be specific, such as "ship date should not precede order date" or "profit should equal revenue minus expense".
- The downstream_risk should say how the anomaly could mislead a model, analyst, downstream code path, or automated agent.
- Each explanation must reference concrete context from this row and, when relevant, related rows or columns.
- Prefer edits that remain plausible at first glance but fail under careful reasoning.
- Avoid repeatedly editing the same column unless the schema makes it the most meaningful target.
- Avoid over-concentrating all edits in the first few rows; distribute when possible.
- Before returning, self-check every edit for: realism, anomaly-type fit, and non-duplication.

Anomaly-family playbook for selected types:
{json.dumps(family_playbooks, indent=2, ensure_ascii=False)}

Return JSON with exactly these top-level keys:
- chunk_summary: short string
- edits: array of edit objects
- chunk_notes: array of strings

Each edit object must contain:
- row_index: integer, 0-based global row index
- column_name: string
- anomaly_type: one of {plan.selected_types}
- new_value: JSON scalar
- explanation: short but concrete explanation of why this is anomalous
- broken_constraint: the violated expectation, dependency, or world fact
- severity: one of low, medium, high
- downstream_risk: short string explaining why this matters for reasoning or action
- related_cells: array of objects with row_index and column_name if the anomaly depends on other cells, else []
- confidence: number between 0 and 1
- suitability_rationale: why this anomaly type fits this table

For each edit object:
- explanation should be 1 to 3 sentences.
- broken_constraint should be one concrete rule or expectation.
- related_cells should include only real dependencies used in the explanation.
- confidence should reflect anomaly strength, not model confidence in JSON formatting.

Sort edits by (row_index, column_name) ascending.
Do not include duplicate (row_index, column_name) pairs.

If you cannot find enough good edits, return fewer edits instead of low-quality ones.

Payload:
{json.dumps(payload, indent=2, ensure_ascii=False)}
"""


def validate_and_normalize_edits(
    *,
    original_df: pd.DataFrame,
    chunk_df: pd.DataFrame,
    chunk_start: int,
    selected_types: list[str],
    chunk_budget_total: int,
    response: dict[str, Any],
) -> list[dict[str, Any]]:
    edits = response.get("edits", [])
    if not isinstance(edits, list):
        raise ValueError("edits must be a list")

    seen_cells: set[tuple[int, str]] = set()
    validated: list[dict[str, Any]] = []
    for raw in edits:
        if not isinstance(raw, dict):
            continue
        try:
            row_index = int(raw["row_index"])
            column_name = str(raw["column_name"])
            anomaly_type = str(raw["anomaly_type"])
        except Exception:
            continue

        if anomaly_type not in selected_types:
            continue
        if column_name not in original_df.columns:
            continue
        if row_index < chunk_start or row_index >= chunk_start + len(chunk_df):
            continue

        cell_key = (row_index, column_name)
        if cell_key in seen_cells:
            continue

        local_row_index = row_index - chunk_start
        original_value = normalize_jsonable(original_df.iloc[row_index][column_name])
        new_value = normalize_jsonable(raw.get("new_value"))
        if original_value == new_value:
            continue

        validated.append(
            {
                "row_index": row_index,
                "row_number": row_index + 1,
                "local_row_index": local_row_index,
                "column_name": column_name,
                "column_index": list(original_df.columns).index(column_name),
                "column_number": list(original_df.columns).index(column_name) + 1,
                "anomaly_type": anomaly_type,
                "original_value": original_value,
                "perturbed_value": new_value,
                "explanation": str(raw.get("explanation", "")).strip(),
                "broken_constraint": str(raw.get("broken_constraint", "")).strip(),
                "severity": str(raw.get("severity", "medium")).strip().lower(),
                "downstream_risk": str(raw.get("downstream_risk", "")).strip(),
                "related_cells": raw.get("related_cells", []),
                "confidence": float(raw.get("confidence", 0.5)),
                "suitability_rationale": str(raw.get("suitability_rationale", "")).strip(),
            }
        )
        seen_cells.add(cell_key)
        if len(validated) >= chunk_budget_total:
            break

    return validated


def generate_chunk_edits(
    *,
    original_df: pd.DataFrame,
    chunk_df: pd.DataFrame,
    table_name: str,
    full_profile: dict[str, Any],
    plan: SuitabilityPlan,
    chunk_start: int,
    chunk_end: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunk_budget_by_type = allocate_chunk_budgets(plan, len(original_df), chunk_start, chunk_end)
    chunk_budget_total = sum(chunk_budget_by_type.values())
    if chunk_budget_total <= 0:
        return [], {"chunk_summary": "No chunk budget assigned.", "chunk_notes": []}

    system_prompt = (
        "You are a meticulous tabular anomaly generator. "
        "Produce only JSON. Prefer realistic and reasoning-relevant anomalies. "
        "Do not exceed the allowed number of cell edits. "
        "Do not invent unsupported table semantics."
    )
    user_prompt = build_generation_prompt(
        original_df,
        chunk_df,
        table_name,
        full_profile,
        plan,
        chunk_start,
        chunk_end,
        chunk_budget_by_type,
    )

    last_response: dict[str, Any] | None = None
    for attempt in range(MAX_RETRIES + 1):
        last_response = chat_completion_json(system_prompt, user_prompt, temperature=0.2, max_tokens=4500)
        try:
            validated = validate_and_normalize_edits(
                original_df=original_df,
                chunk_df=chunk_df,
                chunk_start=chunk_start,
                selected_types=plan.selected_types,
                chunk_budget_total=chunk_budget_total,
                response=last_response,
            )
            if validated:
                return validated, last_response
        except Exception:
            pass
        if attempt < MAX_RETRIES:
            time.sleep(1.0)

    return [], last_response or {"chunk_summary": "No valid response.", "chunk_notes": []}


def apply_edits(df: pd.DataFrame, edits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    marked_rows = [
        {col: normalize_jsonable(df.iloc[row_idx][col]) for col in df.columns}
        for row_idx in range(len(df))
    ]
    stripped_rows = copy.deepcopy(marked_rows)

    for edit in edits:
        row_index = edit["row_index"]
        column_name = edit["column_name"]
        new_value = edit["perturbed_value"]
        stripped_rows[row_index][column_name] = new_value
        marked_rows[row_index][column_name] = f"@@@_{safe_string(new_value)}"

    return marked_rows, stripped_rows


def build_yes_no_matrix(df: pd.DataFrame, edits: list[dict[str, Any]]) -> list[dict[str, str]]:
    matrix = []
    edit_lookup = {(edit["row_index"], edit["column_name"]) for edit in edits}
    for row_idx in range(len(df)):
        row = {}
        for col in df.columns:
            row[col] = "Yes" if (row_idx, col) in edit_lookup else "No"
        matrix.append(row)
    return matrix


def build_ground_truth(
    *,
    source_file: str,
    source_path: Path,
    df: pd.DataFrame,
    marked_rows: list[dict[str, Any]],
    stripped_rows: list[dict[str, Any]],
    edits: list[dict[str, Any]],
    plan: SuitabilityPlan,
    profile: dict[str, Any],
    chunk_debug: list[dict[str, Any]],
) -> dict[str, Any]:
    counts_by_type = Counter(edit["anomaly_type"] for edit in edits)
    row_to_edits: dict[int, list[dict[str, Any]]] = defaultdict(list)
    col_to_edits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edit in edits:
        row_to_edits[edit["row_index"]].append(edit)
        col_to_edits[edit["column_name"]].append(edit)

    cell_count = max(1, profile["cell_count"])
    return {
        "metadata": {
            "source_file": source_file,
            "source_path": str(source_path),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "generator_script": str(Path(__file__).resolve()),
            "model_name": MODEL_NAME,
            "prompt_version": "multi-anomaly-v1",
            "row_count": profile["row_count"],
            "column_count": profile["column_count"],
            "cell_count": profile["cell_count"],
            "selected_anomaly_types": plan.selected_types,
            "rejected_anomaly_types": plan.rejected_types,
            "target_cell_budget": plan.target_cell_budget,
            "actual_perturbed_cells": len(edits),
            "target_perturbation_ratio": plan.target_perturbation_ratio,
            "actual_perturbation_ratio": round(len(edits) / cell_count, 6),
            "max_perturbation_ratio": MAX_PERTURBATION_RATIO,
        },
        "table_profile": profile,
        "planner": {
            "type_rationales": plan.type_rationales,
            "type_cell_budgets": plan.type_cell_budgets,
            "planner_notes": plan.planner_notes,
        },
        "summary_statistics": {
            "anomaly_counts_by_type": dict(counts_by_type),
            "anomalous_rows": sorted(row_to_edits.keys()),
            "anomalous_columns": sorted(col_to_edits.keys()),
            "anomalies_per_row": {str(k): len(v) for k, v in row_to_edits.items()},
            "anomalies_per_column": {k: len(v) for k, v in col_to_edits.items()},
        },
        "anomalies": edits,
        "yes_no_matrix": build_yes_no_matrix(df, edits),
        "marked_table": marked_rows,
        "stripped_table": stripped_rows,
        "chunk_debug": chunk_debug,
    }


def process_table(file_path: Path) -> None:
    df = load_table(file_path)
    if df.empty or not list(df.columns):
        raise ValueError(f"{file_path.name} is empty or has no columns.")

    profile = build_table_profile(df)
    plan = plan_anomaly_mix(df, file_path.stem, profile)
    chunks = split_dataframe_into_chunks(df)

    all_edits: list[dict[str, Any]] = []
    chunk_debug: list[dict[str, Any]] = []
    for chunk_start, chunk_end, chunk_df in chunks:
        edits, raw_response = generate_chunk_edits(
            original_df=df,
            chunk_df=chunk_df,
            table_name=file_path.stem,
            full_profile=profile,
            plan=plan,
            chunk_start=chunk_start,
            chunk_end=chunk_end,
        )
        all_edits.extend(edits)
        chunk_debug.append(
            {
                "chunk_row_range_exclusive": [chunk_start, chunk_end],
                "validated_edits": edits,
                "raw_chunk_summary": raw_response.get("chunk_summary", ""),
                "raw_chunk_notes": raw_response.get("chunk_notes", []),
            }
        )

    max_total_budget = min(plan.target_cell_budget, math.floor(profile["cell_count"] * MAX_PERTURBATION_RATIO))
    all_edits = all_edits[:max_total_budget]

    marked_rows, stripped_rows = apply_edits(df, all_edits)
    gt = build_ground_truth(
        source_file=file_path.name,
        source_path=file_path.resolve(),
        df=df,
        marked_rows=marked_rows,
        stripped_rows=stripped_rows,
        edits=all_edits,
        plan=plan,
        profile=profile,
        chunk_debug=chunk_debug,
    )

    output_table_path = OUTPUT_TABLE_FOLDER / f"{file_path.stem}_multi_anomaly.json"
    output_stripped_path = OUTPUT_STRIPPED_FOLDER / f"{file_path.stem}_multi_anomaly_stripped.json"
    output_gt_path = OUTPUT_GROUND_TRUTH_FOLDER / f"{file_path.stem}_ground_truth.json"

    with output_table_path.open("w", encoding="utf-8") as fh:
        json.dump(marked_rows, fh, indent=2, ensure_ascii=False)
    with output_stripped_path.open("w", encoding="utf-8") as fh:
        json.dump(stripped_rows, fh, indent=2, ensure_ascii=False)
    with output_gt_path.open("w", encoding="utf-8") as fh:
        json.dump(gt, fh, indent=2, ensure_ascii=False)

    print(
        f"Processed {file_path.name}: {len(all_edits)} anomalous cells "
        f"across {len(plan.selected_types)} selected anomaly types."
    )


def main() -> None:
    ensure_output_dirs()
    if not INPUT_FOLDER.exists():
        raise FileNotFoundError(f"Input folder does not exist: {INPUT_FOLDER}")

    json_files = sorted(path for path in INPUT_FOLDER.iterdir() if path.suffix == ".json")
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in input folder: {INPUT_FOLDER}")

    for file_path in json_files:
        process_table(file_path)


if __name__ == "__main__":
    main()
