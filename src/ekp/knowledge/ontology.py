"""Ontology access layer.

Loads the OWL/Turtle ontology with rdflib, exposes it through SPARQL-backed
accessors, validates entries against SHACL shapes, and provides the
vocabulary matching that grounds component classification and failure-mode
detection.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, SKOS

from ekp.config import DATA_DIR

ONTOLOGY_PATH = DATA_DIR / "ontology" / "triage.ttl"
SHAPES_PATH = DATA_DIR / "ontology" / "shapes.ttl"

TRI = Namespace("https://example.org/triage#")

SIGNATURE_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
# "held by mdm_ctl", "holder: wlan_scan", "wakelock holder `mdm_ctl`"
HOLDER_RE = re.compile(r"(?:held by|holder:?|holder is)\s+`?([a-z][a-z0-9_]*)", re.IGNORECASE)

# Scoring weights for component classification. Exact signatures are the
# strongest evidence a component emitted the failure; prefixes are next;
# free-text aliases are weakest because reporters describe symptoms, which
# often surface far from the faulty block.
W_EXACT_SIGNATURE = 5.0
W_SIGNATURE_PREFIX = 3.0
W_ALIAS = 1.0
W_ALIAS_MULTIWORD = 1.5


def _local(uri: URIRef) -> str:
    return str(uri).rsplit("#", 1)[-1]


def phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Compile a case-insensitive matcher for a vocabulary phrase.

    Short tokens (<= 3 chars, e.g. "nr", "sim", "mic") must match a whole word,
    optionally plural, so "sim" does not fire on "similar". Longer phrases
    match at a word start and may carry a suffix ("lpddr" matches "lpddr5x",
    "disconnect" matches "disconnecting").
    """
    escaped = re.escape(phrase.lower())
    if len(phrase) <= 3:
        return re.compile(rf"(?<![a-z0-9]){escaped}s?(?![a-z0-9])")
    return re.compile(rf"(?<![a-z0-9]){escaped}")


class ComponentCandidate(BaseModel):
    component: str
    score: float
    evidence: list[str]


@dataclass(frozen=True)
class ComponentInfo:
    id: str
    label: str
    subsystem: str
    team: str
    team_channel: str
    escalation_team: str | None
    drivers: tuple[str, ...]
    aliases: tuple[str, ...]
    signature_prefixes: tuple[str, ...]
    signatures: tuple[str, ...]
    depends_on: tuple[str, ...]
    holder_prefixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FailureModeInfo:
    id: str
    label: str
    base_severity: str
    keywords: tuple[str, ...]


@dataclass
class ValidationReport:
    conforms: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"SHACL conforms: {self.conforms}"]
        lines += [f"  VIOLATION: {v}" for v in self.violations]
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


_COMPONENT_QUERY = """
PREFIX tri: <https://example.org/triage#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?c ?label ?subLabel ?teamLabel ?channel ?escLabel WHERE {
    ?c a tri:Component ;
       rdfs:label ?label ;
       tri:partOf ?sub ;
       tri:ownedBy ?team .
    ?sub rdfs:label ?subLabel .
    ?team rdfs:label ?teamLabel ;
          tri:channel ?channel .
    OPTIONAL { ?team tri:escalatesTo ?esc . ?esc rdfs:label ?escLabel . }
}
ORDER BY ?c
"""

_FAILURE_MODE_QUERY = """
PREFIX tri: <https://example.org/triage#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?fm ?label ?sevLabel WHERE {
    ?fm a tri:FailureMode ;
        rdfs:label ?label ;
        tri:baseSeverity ?sev .
    ?sev rdfs:label ?sevLabel .
}
ORDER BY ?fm
"""

_DEPENDENTS_QUERY = """
PREFIX tri: <https://example.org/triage#>
SELECT ?dependent WHERE { ?dependent tri:dependsOn ?target . }
"""


class Ontology:
    def __init__(self, path: Path = ONTOLOGY_PATH, shapes_path: Path = SHAPES_PATH) -> None:
        self.path = path
        self.shapes_path = shapes_path
        self.graph = Graph()
        self.graph.parse(path, format="turtle")

    # ----- accessors --------------------------------------------------------

    def _strings(self, subject: URIRef, predicate: URIRef) -> tuple[str, ...]:
        return tuple(sorted(str(o) for o in self.graph.objects(subject, predicate)))

    @cached_property
    def components(self) -> dict[str, ComponentInfo]:
        out: dict[str, ComponentInfo] = {}
        for row in self.graph.query(_COMPONENT_QUERY):
            uri = row.c
            drivers = tuple(
                sorted(str(self.graph.value(d, RDFS.label)) for d in self.graph.objects(uri, TRI.hasDriver))
            )
            out[_local(uri)] = ComponentInfo(
                id=_local(uri),
                label=str(row.label),
                subsystem=str(row.subLabel),
                team=str(row.teamLabel),
                team_channel=str(row.channel),
                escalation_team=str(row.escLabel) if row.escLabel else None,
                drivers=drivers,
                aliases=self._strings(uri, SKOS.altLabel),
                signature_prefixes=self._strings(uri, TRI.signaturePrefix),
                signatures=self._strings(uri, TRI.signature),
                depends_on=tuple(sorted(_local(o) for o in self.graph.objects(uri, TRI.dependsOn))),
                holder_prefixes=self._strings(uri, TRI.holderPrefix),
            )
        return out

    @cached_property
    def failure_modes(self) -> dict[str, FailureModeInfo]:
        out: dict[str, FailureModeInfo] = {}
        for row in self.graph.query(_FAILURE_MODE_QUERY):
            out[_local(row.fm)] = FailureModeInfo(
                id=_local(row.fm),
                label=str(row.label),
                base_severity=str(row.sevLabel),
                keywords=self._strings(row.fm, TRI.keyword),
            )
        return out

    @cached_property
    def platforms(self) -> dict[str, tuple[str, ...]]:
        out = {}
        for p in self.graph.subjects(RDF.type, TRI.Platform):
            label = str(self.graph.value(p, RDFS.label))
            out[label] = (label.lower(), *self._strings(p, SKOS.altLabel))
        return out

    @cached_property
    def driver_to_component(self) -> dict[str, str]:
        return {d: c.id for c in self.components.values() for d in c.drivers}

    def dependents_of(self, component_id: str) -> list[str]:
        rows = self.graph.query(_DEPENDENTS_QUERY, initBindings={"target": TRI[component_id]})
        return sorted(_local(r.dependent) for r in rows)

    def team_of(self, component_id: str) -> str:
        return self.components[component_id].team

    # ----- vocabulary matching ---------------------------------------------

    @staticmethod
    def extract_signatures(text: str) -> list[str]:
        seen: dict[str, None] = {}
        for m in SIGNATURE_RE.findall(text):
            seen.setdefault(m, None)
        return list(seen)

    def rank_components(self, text: str, signatures: list[str] | None = None) -> list[ComponentCandidate]:
        """Score every component against the report text. Highest score first."""
        lowered = text.lower()
        sigs = signatures if signatures is not None else self.extract_signatures(text)
        ranked: list[ComponentCandidate] = []
        # An exact signature overrides prefix rules: no other component gets prefix credit for it.
        exact_owner = {sig: c.id for c in self.components.values() for sig in c.signatures}
        for comp in self.components.values():
            score = 0.0
            evidence: list[str] = []
            for sig in sigs:
                if sig in comp.signatures:
                    score += W_EXACT_SIGNATURE
                    evidence.append(f"signature {sig}")
                elif sig not in exact_owner and any(sig.startswith(p) for p in comp.signature_prefixes):
                    score += W_SIGNATURE_PREFIX
                    evidence.append(f"signature prefix of {sig}")
            for holder in HOLDER_RE.findall(text):
                if any(holder.lower().startswith(p) for p in comp.holder_prefixes):
                    score += W_EXACT_SIGNATURE
                    evidence.append(f"holder {holder}")
            for alias in comp.aliases:
                if phrase_pattern(alias).search(lowered):
                    score += W_ALIAS_MULTIWORD if " " in alias else W_ALIAS
                    evidence.append(f"alias '{alias}'")
            if score:
                ranked.append(ComponentCandidate(component=comp.id, score=score, evidence=evidence))
        ranked.sort(key=lambda c: (-c.score, c.component))
        return ranked

    def detect_failure_mode(self, text: str) -> str | None:
        """Pick the failure mode whose keywords match; ties go to the more severe mode."""
        lowered = text.lower()
        hits: Counter[str] = Counter()
        for fm in self.failure_modes.values():
            for kw in fm.keywords:
                if phrase_pattern(kw).search(lowered):
                    hits[fm.id] += 1
        if not hits:
            return None
        return min(hits, key=lambda f: (-hits[f], self.failure_modes[f].base_severity, f))

    def detect_platform(self, text: str) -> str | None:
        lowered = text.lower()
        for label, names in sorted(self.platforms.items()):
            if any(re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", lowered) for n in names):
                return label
        return None

    # ----- validation -------------------------------------------------------

    def validate(self) -> ValidationReport:
        """SHACL validation plus checks SHACL cannot express (cross-entry ambiguity)."""
        from pyshacl import validate as shacl_validate

        shapes = Graph().parse(self.shapes_path, format="turtle")
        conforms, results_graph, _ = shacl_validate(self.graph, shacl_graph=shapes, inference="none")
        sh = Namespace("http://www.w3.org/ns/shacl#")
        violations = sorted(
            f"{_local(results_graph.value(r, sh.focusNode))}: {results_graph.value(r, sh.resultMessage)}"
            for r in results_graph.subjects(RDF.type, sh.ValidationResult)
        )
        warnings: list[str] = []
        alias_owner: dict[str, list[str]] = {}
        for comp in self.components.values():
            for alias in comp.aliases:
                alias_owner.setdefault(alias, []).append(comp.id)
        for alias, owners in sorted(alias_owner.items()):
            if len(owners) > 1:
                warnings.append(f"alias '{alias}' is shared by {', '.join(owners)} (ambiguous)")
        prefix_owner: dict[str, list[str]] = {}
        for comp in self.components.values():
            for p in comp.signature_prefixes:
                prefix_owner.setdefault(p, []).append(comp.id)
        for p, owners in sorted(prefix_owner.items()):
            if len(owners) > 1:
                violations.append(f"signature prefix {p} is claimed by {', '.join(owners)}")
        sig_owner: dict[str, list[str]] = {}
        for comp in self.components.values():
            for sig in comp.signatures:
                sig_owner.setdefault(sig, []).append(comp.id)
                shadowed = [o.id for o in self.components.values() if o.id != comp.id
                            and any(sig.startswith(p) for p in o.signature_prefixes)]
                if shadowed:
                    warnings.append(f"exact signature {sig} ({comp.id}) overrides the prefix rule of "
                                    f"{', '.join(shadowed)}")
        for sig, owners in sorted(sig_owner.items()):
            if len(owners) > 1:
                violations.append(f"exact signature {sig} is claimed by {', '.join(owners)}")
        return ValidationReport(conforms=conforms and not violations, violations=violations, warnings=warnings)
