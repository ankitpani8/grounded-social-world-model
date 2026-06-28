"""GeminiModel: implements ModelInterface using the Google Gemini API.

The model receives ONLY narration + question text. Structured event logs,
present-sets, and belief annotations are NEVER passed — the model must infer.

Two prompting conditions:
  "direct" — ask for the answer location only.
  "cot"    — chain-of-thought reasoning, then a final "Answer: <location>" line.

Caching: responses are keyed by (scenario_id, model_id, condition) and
written to a JSON file on disk so re-runs don't re-spend API budget.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gswm.scenarios.generator import Scenario
    from gswm.scenarios.engine import Question

_DIRECT_SYSTEM = (
    "You are answering questions about a short story. "
    "Read the story and question carefully, then answer with ONLY the location name "
    "— a single word or short phrase matching exactly one of the possible locations "
    "mentioned in the story. Do not explain."
)

_COT_SYSTEM = (
    "You are answering questions about a short story. "
    "Read the story and question carefully. "
    "Think step by step about what each person knows and believes. "
    'Then end your response with exactly the line "Answer: <location>" '
    "where <location> is a single location name from the story."
)

_DIRECT_USER_TMPL = "{narration}\n\nQuestion: {question}\n\nPossible locations: {locations}\n\nAnswer (location only):"

_COT_USER_TMPL = "{narration}\n\nQuestion: {question}\n\nPossible locations: {locations}\n\nThink step by step, then give your final answer as: Answer: <location>"


class GeminiModel:
    """Gemini model wrapped in the ModelInterface contract."""

    def __init__(
        self,
        model_id: str = "gemini-2.0-flash",
        condition: str = "direct",
        cache_path: Path | None = None,
        max_retries: int = 1,
    ) -> None:
        if condition not in ("direct", "cot"):
            raise ValueError(f"condition must be 'direct' or 'cot', got {condition!r}")

        self.model_id = model_id
        self.condition = condition
        self.max_retries = max_retries
        self.name = f"GeminiModel({model_id},{condition})"

        self._cache_path = cache_path
        self._cache: dict[str, str] = {}
        if cache_path is not None and Path(cache_path).exists():
            with open(cache_path) as f:
                self._cache = json.load(f)

        self._parse_failures: list[dict] = []
        self._call_count = 0

        # Lazy init — don't read key at import time
        self._client = None

    def _get_client(self):
        if self._client is None:
            import google.genai as genai
            key_path = Path.home() / ".gswm-secrets" / "gemini.txt"
            api_key = key_path.read_text().strip()
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _cache_key(self, scenario_id: str) -> str:
        return f"{scenario_id}|{self.model_id}|{self.condition}"

    def _save_cache(self) -> None:
        if self._cache_path is not None:
            Path(self._cache_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self._cache_path, "w") as f:
                json.dump(self._cache, f, indent=2)

    def _build_prompt(self, narration: str, question_text: str, containers: list[str]) -> tuple[str, str]:
        locations = ", ".join(containers)
        if self.condition == "direct":
            system = _DIRECT_SYSTEM
            user = _DIRECT_USER_TMPL.format(
                narration=narration, question=question_text, locations=locations
            )
        else:
            system = _COT_SYSTEM
            user = _COT_USER_TMPL.format(
                narration=narration, question=question_text, locations=locations
            )
        return system, user

    def _call_api(self, system: str, user: str) -> str:
        import google.genai as genai
        client = self._get_client()
        self._call_count += 1
        config = genai.types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
        )
        response = client.models.generate_content(
            model=self.model_id,
            contents=user,
            config=config,
        )
        return response.text.strip()

    def _parse_answer(self, raw: str, containers: list[str]) -> str | None:
        """Extract the predicted location from raw response."""
        raw_lower = raw.lower()
        containers_lower = {c.lower(): c for c in containers}

        if self.condition == "cot":
            # Look for "Answer: <location>" line first
            match = re.search(r"answer:\s*([^\n]+)", raw, re.IGNORECASE)
            if match:
                candidate = match.group(1).strip().rstrip(".").lower()
                if candidate in containers_lower:
                    return containers_lower[candidate]
                # Candidate might contain the location — scan it
                for c_lower, c_orig in containers_lower.items():
                    if re.search(r"\b" + re.escape(c_lower) + r"\b", candidate):
                        return c_orig

        # Search for any container name in the full response
        for c_lower, c_orig in containers_lower.items():
            if re.search(r"\b" + re.escape(c_lower) + r"\b", raw_lower):
                return c_orig

        return None

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        """Return predicted location. Uses only narration + question text."""
        cache_key = self._cache_key(scenario.scenario_id)
        if cache_key in self._cache:
            return self._cache[cache_key]

        system, user = self._build_prompt(
            narration=scenario.narration,
            question_text=question.text,
            containers=scenario.containers,
        )

        for attempt in range(self.max_retries + 1):
            try:
                raw = self._call_api(system, user)
            except Exception as e:
                if attempt < self.max_retries:
                    time.sleep(8)  # longer wait for 503 UNAVAILABLE
                    continue
                raw = ""
                self._parse_failures.append({
                    "scenario_id": scenario.scenario_id,
                    "reason": f"api_error: {e}",
                })
                result = scenario.containers[0]  # fallback: first container
                self._cache[cache_key] = result
                self._save_cache()
                return result

            parsed = self._parse_answer(raw, scenario.containers)
            if parsed is not None:
                self._cache[cache_key] = parsed
                self._save_cache()
                return parsed

            if attempt < self.max_retries:
                continue

            # All retries exhausted — log miss
            self._parse_failures.append({
                "scenario_id": scenario.scenario_id,
                "raw": raw[:200],
                "containers": scenario.containers,
                "condition": self.condition,
            })
            # Return first container as fallback (not counted as correct; containers[0] is arbitrary)
            result = scenario.containers[0]
            self._cache[cache_key] = result
            self._save_cache()
            return result

    @property
    def parse_failures(self) -> list[dict]:
        return list(self._parse_failures)

    @property
    def call_count(self) -> int:
        return self._call_count
