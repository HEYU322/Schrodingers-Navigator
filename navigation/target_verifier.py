"""Bounded CPU evidence and lazy, fail-closed ObjectNav completion verification.

No Habitat/GT inputs. Entity dictionaries and ordinary exploration are untouched.
Target verification is always active; completion fails closed when unverified.
"""
import base64
from collections import Counter, deque
from dataclasses import dataclass, field
import json
import os
from llm_utils.prompt_config import config_value


MAX_TARGET_VERIFICATION_CANDIDATES = 3
MAX_TARGET_VERIFIER_REQUESTS = 8
MAX_ATTEMPTS = 2
MAX_TOKENS = 128
PROMPT = '''You are verifying one visual object detection for robot navigation.

The highlighted region is claimed to be an instance of:
<TARGET_CATEGORY>

Judge only the highlighted region.

Return true only if the highlighted region visibly contains the requested target object.

Do not infer the target from nearby objects or room layout.
If evidence is ambiguous, occluded, or insufficient, return false.

Return only JSON:
{"is_target": true}
or
{"is_target": false}'''



def settings():
    return dict(model=config_value("NAV_VISION_MODEL"), thinking=False, temperature=0,
                max_tokens=MAX_TOKENS, max_candidates=MAX_TARGET_VERIFICATION_CANDIDATES,
                max_requests=MAX_TARGET_VERIFIER_REQUESTS, max_attempts=MAX_ATTEMPTS,
                evidence_limit=2, cache_policy='entity+evidence_version',
                prompt=PROMPT)


def parse_verdict(content):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    data = json.loads(content, object_pairs_hook=unique_pairs)
    if not isinstance(data, dict) or set(data) != {'is_target'} or type(data['is_target']) is not bool:
        raise ValueError('Expected exactly one boolean is_target field')
    return data['is_target']


def png(array):
    import cv2
    ok, encoded = cv2.imencode('.png', array)
    if not ok:
        raise ValueError('Evidence encoding failed')
    return encoded.tobytes()


def package_evidence(rgb, mask):
    """Input is mapper's source BGR frame; PNG displays the original RGB colors."""
    import cv2
    import numpy as np
    rgb = np.asarray(rgb)
    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or mask.shape != rgb.shape[:2]:
        raise ValueError('Invalid source RGB/mask shape or type')
    mask = mask > 0
    if not mask.any():
        raise ValueError('Empty target mask')
    y, x = np.where(mask)
    overlay = rgb.copy()
    overlay[mask] = np.rint(.65 * overlay[mask] + .35 * np.array([0, 255, 255])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
    return dict(rgb_png=png(rgb), mask_png=png(mask.astype(np.uint8)*255),
                overlay_png=png(overlay), mask_bbox=[int(x.min()), int(y.min()), int(x.max()), int(y.max())])


def request_verdict(evidence, target_class):
    """Exactly one HTTP attempt. Retry and budget accounting belong to the sidecar."""
    import requests
    from llm_utils.gpt_request import _get_api_key
    base = os.environ.get('NAV_API_BASE_URL', '').rstrip('/')
    key = _get_api_key()
    if not base or not key:
        raise ValueError('Verifier endpoint/authentication not configured')
    def image(data):
        return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}}
    payload = dict(model=config_value("NAV_VISION_MODEL"), temperature=0, max_tokens=MAX_TOKENS, stream=False,
                   chat_template_kwargs={'enable_thinking': False},
                   response_format={'type': 'json_object'},
                   messages=[{'role': 'user', 'content': [
                       {'type': 'text', 'text': PROMPT.replace('<TARGET_CATEGORY>', target_class)
                        + '\nImage 1 is the original source frame. Image 2 highlights the candidate mask.'},
                       image(evidence['rgb_png']), image(evidence['overlay_png'])]}])
    response = requests.post(base + '/chat/completions',
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'Accept': 'application/json'},
        data=json.dumps(payload), timeout=30,
        verify=os.environ.get('NAV_API_VERIFY_TLS', '1').lower() not in {'0', 'false', 'no'})
    response.raise_for_status()
    body = response.json()
    content = body['choices'][0]['message']['content']
    if body['choices'][0].get('finish_reason') not in (None, 'stop'):
        content = ''  # Truncation is a parse failure, even if a partial JSON looks valid.
    return content, body.get('usage', {})


@dataclass
class EntityState:
    identity: str
    evidence_version: int = 0
    evidence: deque = field(default_factory=lambda: deque(maxlen=2))
    cached_version: int = -1
    status: str = 'UNVERIFIED'


class TargetVerificationState:
    def __init__(self, target_class=None, requester=None):
        self.target_class = target_class
        self.requester = requester or request_verdict
        self.step = 0
        self.entities = {}
        self.pending = {}
        self.counters = Counter()
        self.events = []  # Metadata only; never retain old image payloads in audit events.
        self.request_usage = Counter()
        self.sequence = 0

    def capture(self, candidate, rgb, mask):
        if candidate['class'] != self.target_class:
            return
        self.sequence += 1
        evidence = dict(evidence_id=f'D{self.sequence:06d}', step=self.step,
                        target_class=self.target_class, glee_confidence=float(candidate['confidence']))
        try:
            evidence.update(package_evidence(rgb, mask))
        except Exception:
            evidence['missing_evidence'] = True  # Never log request bodies or exception text.
        self.pending[id(candidate)] = evidence

    def associate(self, candidate, entity):
        evidence = self.pending.pop(id(candidate), None)
        if candidate['class'] != self.target_class or entity['class'] != self.target_class:
            return
        entry = self.entities.setdefault(id(entity), EntityState(f'E{len(self.entities)+1:04d}'))
        entry.evidence_version += 1
        if evidence is None:
            evidence = dict(evidence_id='MISSING', step=self.step, target_class=self.target_class,
                            glee_confidence=float(candidate['confidence']), missing_evidence=True)
        evidence.update(entity_identity=entry.identity, evidence_version=entry.evidence_version)
        entry.evidence.append(evidence)
        entry.status = 'UNVERIFIED'

    def verify(self, entry):
        if entry.cached_version == entry.evidence_version:
            self.counters['cache_hits'] += 1
            return entry.status == 'VERIFIED_TRUE'
        if entry.cached_version >= 0:
            self.counters['reverify_count'] += 1
        entry.cached_version = entry.evidence_version
        entry.status = 'VERIFY_ERROR'
        evidence = entry.evidence[-1] if entry.evidence else {}
        reason = 'MISSING_EVIDENCE'
        attempts = 0
        if all(evidence.get(k) for k in ('rgb_png', 'mask_png', 'overlay_png')):
            for _ in range(MAX_ATTEMPTS):
                if self.counters['verification_requests'] >= MAX_TARGET_VERIFIER_REQUESTS:
                    reason = 'VERIFIER_BUDGET_EXHAUSTED'
                    self.counters['budget_exhausted'] += 1
                    break
                self.counters['verification_requests'] += 1
                attempts += 1
                try:
                    content, usage = self.requester(evidence, self.target_class)
                except Exception:
                    reason = 'REQUEST_FAILURE'
                    self.counters['request_failures'] += 1
                    continue
                if isinstance(usage, dict):
                    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                        value = usage.get(key)
                        if type(value) is int and value >= 0:
                            self.request_usage[key] += value
                try:
                    verdict = parse_verdict(content)
                except (ValueError, TypeError):
                    reason = 'PARSE_FAILURE'
                    self.counters['parse_failures'] += 1
                    continue
                entry.status = 'VERIFIED_TRUE' if verdict else 'VERIFIED_FALSE'
                reason = entry.status
                break
        self.counters[entry.status.lower()] += 1
        self.events.append(dict(entity_identity=entry.identity, evidence_version=entry.evidence_version,
            evidence_id=evidence.get('evidence_id', 'MISSING'), source_step=evidence.get('step'),
            target_class=self.target_class, status=entry.status, reason=reason, attempts=attempts,
            mask_bbox=evidence.get('mask_bbox'), glee_confidence=evidence.get('glee_confidence')))
        return entry.status == 'VERIFIED_TRUE'

    def eligible(self, mapper, target_class, walkable_mask=None):
        self.counters['completion_checks'] += 1
        if target_class != self.target_class:
            self.counters['target_mismatch'] += 1
            return []
        candidates = [ent for ent in mapper.object_entities if ent['class'] == target_class]
        from runtime.optimizations import validate_walkable
        nav = mapper.navigable_gs
        mask = mapper.get_walkable_mask() if walkable_mask is None else validate_walkable(walkable_mask, nav)
        nav = nav[mask]
        def relevance(entity):
            import numpy as np
            from dream_utils.gaussian import gs_2d_distance_torch
            dist = gs_2d_distance_torch(nav, entity['gs'])
            near_nav = float(dist.min()) if dist is not None and len(dist) else float('inf')
            cloud = entity['gs']
            near_agent = float(np.linalg.norm(cloud[:, :2]-mapper.current_position[:2], axis=1).min()) if len(cloud) else float('inf')
            return near_nav, near_agent
        try:
            candidates.sort(key=relevance)
        except Exception:
            self.counters['relevance_error'] += 1
            return []
        for entity in candidates[:MAX_TARGET_VERIFICATION_CANDIDATES]:
            entry = self.entities.get(id(entity))
            if entry is None:
                entry = self.entities.setdefault(id(entity), EntityState(f'E{len(self.entities)+1:04d}'))
            self.verify(entry)
        return [ent for ent in candidates if (id(ent) in self.entities
                and self.entities[id(ent)].cached_version == self.entities[id(ent)].evidence_version
                and self.entities[id(ent)].status == 'VERIFIED_TRUE')]

    def snapshot(self):
        keys = ('verification_requests', 'cache_hits', 'verified_true', 'verified_false', 'verify_error',
                'reverify_count', 'budget_exhausted', 'request_failures', 'parse_failures', 'completion_checks')
        return dict(config=settings(), counters={**{k: self.counters[k] for k in keys}, **self.counters},
                    usage=dict(self.request_usage), events=list(self.events))


def reset(mapper, target_class=None):
    mapper.target_verification_state = TargetVerificationState(target_class)


def state(mapper):
    return getattr(mapper, 'target_verification_state', None)


def capture(mapper, candidate, mask):
    side = state(mapper)
    if side is not None:
        side.capture(candidate, mapper.current_rgb, mask)


def associate(mapper, candidate, entity):
    side = state(mapper)
    if side is not None:
        side.associate(candidate, entity)


def completion_entities(mapper, target_class, walkable_mask=None):
    side = state(mapper)
    return side.eligible(mapper, target_class, walkable_mask=walkable_mask) if side is not None else []


def snapshot(mapper):
    side = state(mapper)
    return side.snapshot() if side is not None else {'config': settings(), 'counters': {}, 'events': []}
