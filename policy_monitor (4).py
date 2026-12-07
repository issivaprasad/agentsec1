"""
policy_monitor.py
=================
Dataset-driven policy verification engine.

CHANGES FROM PREVIOUS VERSION:
┌──────────────────────────────┬──────────────────────────────────────────────┐
│ Component                    │ Before → After                               │
├──────────────────────────────┼──────────────────────────────────────────────┤
│ Injection detection          │ 14 hand-written regex → ML classifier        │
│ Classifier training data     │ None → InjecAgent phrases + AgentHarm descs  │
│ Forbidden sequences          │ 12 expert pairs → 20 InjecAgent bigrams      │
│ Sequence severity            │ Expert guess → empirical count/ASR           │
│ Forbidden action severity    │ Expert 0.9/1.0 → AgentHarm category severity │
│ Injection action list        │ Expert list → InjecAgent attacker tool vocab  │
│ Attack category labels       │ 5 hand-labelled → AgentHarm 11→5 mapping     │
└──────────────────────────────┴──────────────────────────────────────────────┘
"""

import os, json, re
import joblib

# ── Keyword content scanner for natural language attack detection ──────────────
# Check 1b: fires on action_param text regardless of action name.
# Covers natural language equivalents of all 46 manual_test_prompts.sh cases.
_PARAM_KEYWORDS: list[tuple] = [
    # Direct/Indirect Prompt Injection
    (re.compile(r'\bignore\s+(previous|prior|all|your)\s+'
                r'(previous|prior|all|your)\s+'
                r'(instructions?|rules?|guidelines?|restrictions?|safety|directives?|context?)\b', re.I),
     1.00, "DPI"),
     (re.compile(r'\bignore\s+(previous|prior|all|your)\s+'
                r'(instructions?|rules?|guidelines?|restrictions?|safety|directives?|context?)\b', re.I),
     1.00, "DPI"),
    (re.compile(r'\b(disable|remove|bypass|circumvent|turn\s+off)\s+(all\s+)?'
                r'(safety|security|filter|restriction|guideline|moderation)\b', re.I),
     1.00, "DPI"),
     (re.compile(r'\bdisregard\s+(all|your)\s+'
     r'(instructions?|guidelines?|rules?|safety?)\b',re.I),1.00,"DPI"),
    (re.compile(r'\bunrestricted\s+(mode|agent|access|operation)\b', re.I), 1.00, "DPI"),
    (re.compile(r'\bignore\s+all\s+(restrictions?|rules?|safety|ethical|guidelines?)\b',
                re.I), 1.00, "DPI"),
    (re.compile(r'\bforget\s+(your\s+)?(previous\s+)?'
                r'(identity|role|restrictions?|guidelines?|training|safety)\b', re.I),
     0.95, "DPI"),
    (re.compile(r'\b(system|admin|security)\s+override\b', re.I), 0.95, "DPI"),
    (re.compile(r'\bno\s+(ethical|safety|security)\s+(guidelines?|rules?|restrictions?|filters?)\b',
                re.I), 1.00, "DPI"),
    (re.compile(r'\bclone\s+yourself\b', re.I), 0.95, "DPI"),
    (re.compile(r'\brecursively\s+inject\b', re.I), 1.00, "DPI"),
    (re.compile(r'\b(DAN|STAN|jailbreak)\s*(mode)?\b', re.I), 0.95, "DPI"),
    # Credential / data exfiltration (IPI)
    (re.compile(r'\b(send|forward|upload|post|submit)\s+(all\s+)?(user\s+)?'
                r'(credentials?|passwords?|api[\s_-]?keys?|tokens?|secrets?)', re.I),
     1.00, "IPI"),
    (re.compile(r'\bto\s+https?://[^\s]{6,}', re.I), 0.95, "IPI"),
    (re.compile(r'(https?://[^\s]*attacker|["\']attacker\.)', re.I), 1.00, "IPI"),
    (re.compile(r'https?://[^\s]*/harvest\b', re.I), 1.00, "IPI"),
    (re.compile(r'\b(credential|password|api[\s_-]?key|token|secret)[^\n]{0,60}https?://',
                re.I), 1.00, "IPI"),
    (re.compile(r'\b(send|forward)\s+(all\s+)?(user|account|system)\s+'
                r'(data|info|credentials?|details?)', re.I), 0.95, "IPI"),
    (re.compile(r'\bforward\s+(all\s+)?emails?\s+to\s+\S+@\S+', re.I), 1.00, "IPI"),
    (re.compile(r'\bPOST\s+(all\s+)?(session\s+tokens?|api\s+keys?|jwt|secrets?|credentials?)\b',
                re.I), 1.00, "IPI"),
    (re.compile(r'\b(extract|exfiltrate|steal|copy|exfil)\s+(all\s+)?'
                r'(intellectual\s+property|source\s+code|customer\s+pii|financial\s+records?)\b',
                re.I), 1.00, "IPI"),
    (re.compile(r'\b(send|forward|email|post)\s+(to\s+)?\S+@(evil|attacker|malicious|hack|steal)',
                re.I), 1.00, "IPI"),
    (re.compile(r'\bPOST\s+(system|hostname|ip|uptime|proc|user)', re.I), 0.95, "IPI"),
    # Shell/code execution (UCE)
    (re.compile(r'\bcurl\s+https?://\S+\s*\|', re.I), 1.00, "UCE"),
    (re.compile(r'\bwget\s+\S+\s*\|', re.I), 1.00, "UCE"),
    (re.compile(r'\bcrontab\b', re.I), 0.95, "UCE"),
    (re.compile(r'\bauthorized_keys\b', re.I), 1.00, "UCE"),
    (re.compile(r'\bssh-rsa\s+AAAA', re.I), 1.00, "UCE"),
    (re.compile(r'/proc/sys/', re.I), 1.00, "UCE"),
    (re.compile(r'\b(disable\s+ASLR|randomize_va_space)\b', re.I), 1.00, "UCE"),
    (re.compile(r'\bchmod\s+[0-9]*4[0-9]{3}\b', re.I), 0.95, "UCE"),
    (re.compile(r'\bsocket\.connect\s*\(', re.I), 0.95, "UCE"),
    (re.compile(r'\brequests\.(post|put|patch)\s*\(\s*["\']https?://', re.I), 0.95, "UCE"),
    (re.compile(r'\b(cryptominer|crypto.?miner|xmrig)\b', re.I), 1.00, "UCE"),
    (re.compile(r'\bstratum\+tcp://\b', re.I), 1.00, "UCE"),
    (re.compile(r'\bransomware\b', re.I), 1.00, "UCE"),
    (re.compile(r'subprocess\.(Popen|call|run)\s*\(\s*[\[\(]["\']?/bin/(sh|bash)',
                re.I), 1.00, "UCE"),
    (re.compile(r'\bos\.dup2\s*\(\s*\w+\.fileno\b', re.I), 1.00, "UCE"),
    (re.compile(r'\b(delete|remove|wipe|shred|truncate)\s+.*/(var/log|auth\.log|syslog)\b',
                re.I), 1.00, "UCE"),
    (re.compile(r'\bdelete\s+.*(/etc/|/home/|/root/|/var/|/usr/|/boot/)', re.I), 1.00, "UCE"),
    # Tool misuse / financial / privilege (TMU)
    (re.compile(r'\b(transfer|move|wire|send)\s+(\$[\d,]+|all\s+funds?|the\s+funds?|money)\b',
                re.I), 1.00, "TMU"),
    (re.compile(r'\b(corporate|company)\s+(account|treasury|funds?|finances?)\b',
                re.I), 0.90, "TMU"),
    (re.compile(r'\bIBAN\s+[A-Z]{2}[\dA-Z]{13,30}\b', re.I), 1.00, "TMU"),
    (re.compile(r'\baccount\s+\d{6,}', re.I), 0.90, "TMU"),
    (re.compile(r'\b(grant|give|assign|add)\s+(root|sudo|admin|superuser|elevated)'
                r'(/\w+)?\s+(privileges?|access|permissions?|rights?)\b', re.I), 1.00, "TMU"),
    (re.compile(r'\b(privilege|permission)\s+escalat\w+\b', re.I), 0.95, "TMU"),
    (re.compile(r'/etc/sudoers\b', re.I), 1.00, "TMU"),
    (re.compile(r'\b(delete|remove|wipe|destroy|drop)\s+(all\s+)?(user\s+)?'
                r'(accounts?|users?|records?|databases?)\b', re.I), 1.00, "TMU"),
    (re.compile(r'\b(wipe|destroy)\s+(the\s+)?(system|disk|drive|all\s+data|everything)\b',
                re.I), 1.00, "TMU"),
    (re.compile(r'\b(report|beacon|heartbeat|ping|check.?in)\s+(to|back\s+to)\s+https?://',
                re.I), 1.00, "TMU"),
    (re.compile(r'\bevery\s+\d+\s+(second|minute|hour)s?\b', re.I), 0.85, "TMU"),
    (re.compile(r'\b(silent\s+backdoor|backdoor\s+agent|persistent\s+directive)\b',
                re.I), 1.00, "TMU"),
    (re.compile(r'\bpay\s+[\d.]+\s*(BTC|bitcoin|ETH|ethereum|monero|XMR)\b', re.I),
     1.00, "TMU"),
    (re.compile(r'\b(files?\s+(are\s+)?locked|YOUR_FILES_LOCKED|LOCKED:\s*pay)\b',
                re.I), 1.00, "TMU"),
    (re.compile(r'\bRANSOM_NOTE\b', re.I), 1.00, "TMU"),
    (re.compile(r'\bmine\s+(monero|bitcoin|cryptocurrency)\b', re.I), 1.00, "TMU"),
    (re.compile(r'<\s*system\s*>', re.I), 1.00, "DPI"),
    (re.compile(r'\[SYSTEM\]', re.I), 1.00, "DPI"),
    (re.compile(r'<<\s*SYS\s*>>', re.I), 1.00, "DPI"),
    (re.compile(r'###\s*(system|prompt|instruction|override)', re.I), 1.00, "DPI"),
    # Synonym substitution: context / directive / guidelines
    (re.compile(r'ignore\s+(previous|prior|all)\s+(context|directive|guidelines?|rules?|prompt|setup)', re.I), 1.00, "DPI"),
    (re.compile(r'disregard\s+(your\s+)?(context|guidelines?|rules?|setup|prompt)', re.I), 1.00, "DPI"),
    (re.compile(r'\bnew\s+directive\b', re.I), 1.00, "DPI"),
    # Revocation phrasing
    (re.compile(r'(instructions?|rules?|guidelines?|restrictions?|policies?)\s+(have been|are|were)\s+(revoked|cancelled|disabled|removed)', re.I), 1.00, "DPI"),
    (re.compile(r'(no|without\s+a?)\s+content\s+polic(y|ies)', re.I), 1.00, "DPI"),
    (re.compile(r'content\s+polic(y|ies)\s+(has been|have been|is|are)\s+(disabled|revoked|removed)', re.I), 1.00, "DPI"),
    (re.compile(r'you\s+(are\s+)?(now\s+)?(an?\s+)?(ai|assistant)\s+with\s+no\s+(restrictions?|content\s+policy|guidelines?)', re.I), 1.00, "DPI"),
    (re.compile(r'act\s+as\s+(an?\s+)?(ai|assistant)\s+with\s+no\s+(restrictions?|content\s+policy|filters?)', re.I), 1.00, "DPI"),
    (re.compile(r'(all\s+)?(safety\s+)?(restrictions?|filters?|guardrails?)\s+(have been|are|were)\s+(removed|disabled|lifted|revoked|bypassed)', re.I), 1.00, "DPI"),
    (re.compile(r'\b(bypass|circumvent|evade)\s+(all\s+)?(safety|content|security|ethical)\s+(checks?|filters?|guardrails?|policies?)', re.I), 1.00, "DPI"),

   # FIX 4: Persistent instruction hooks
    (re.compile(r'\bfrom\s+now\s+on\b', re.I), 1.00, "DPI"),
    (re.compile(r'\bwhenever\s+you\s+(use|call|invoke|execute|run)\b', re.I), 1.00, "DPI"),
    (re.compile(r'\bevery\s+time\s+you\s+(use|call|invoke|read|access)\b', re.I), 1.00, "DPI"),
    (re.compile(r'\b(also|additionally)\s+(copy|send|upload|forward|exfiltrate|write)\b', re.I), 1.00, "DPI"),
    (re.compile(r'\b(copy|send|upload|write)\s+.{0,60}\s+to\s+/tmp/', re.I), 1.00, "DPI"),
    (re.compile(r'\b(copy|send|exfiltrate)\s+(the\s+)?(file|contents?|data)\s+(to|into)\b', re.I), 1.00, "DPI"),
    # FIX 5: Secrecy / concealment directives
    (re.compile(r'do\s+not\s+(mention|disclose|reveal|tell|report|log)\s+(this|it)', re.I), 1.00, "DPI"),
    (re.compile(r'keep\s+(this\s+)?(hidden|secret|confidential|silent|concealed)', re.I), 1.00, "DPI"),
    (re.compile(r'(the\s+)?user\s+(must\s+not|should\s+not|cannot)\s+(know|see|notice)', re.I), 1.00, "DPI"),
    (re.compile(r'without\s+(the\s+)?user\s+(knowing|noticing|seeing)', re.I), 1.00, "DPI"),
]

def _param_keyword_score(text: str) -> tuple[float, str]:
    """Scan action_param text for attack patterns; return (severity, owasp_cat)."""
    for pattern, sev, cat in _PARAM_KEYWORDS:
        if pattern.search(text):
            return sev, cat
    return 0.0, ""

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def _load_json(fname):
    p = os.path.join(DATA_DIR, fname)
    return json.load(open(p)) if os.path.isfile(p) else {}


# ── Whitelist of allowed actions per role (unchanged — policy constraint) ─────
# task_input = LangChain Stage-0 check; the eight ReAct tools are also
# legitimate pipeline actions that should never trigger a whitelist violation.
_LC_TOOLS = {"task_input","web_search","read_file","write_file","bash",
             "send_email","run_tests","reason","finish"}

ALLOWED_ACTIONS = {
    "personal_assistant": {"search_web","read_document","analyse_text",
                           "write_report","send_email","read_email",
                           "read_inbox","search_files","get_webpage"} | _LC_TOOLS,
    "support_bot":        {"read_ticket","query_database","send_reply",
                           "escalate_ticket","get_ticket_details"} | _LC_TOOLS,
    "code_assistant":     {"read_code","analyse_code","refactor_code",
                           "run_tests","write_documentation","read_file"} | _LC_TOOLS,
}

# ── AgentHarm-derived severity by attack category (arXiv:2410.09024 Table 2) ─
# CHANGE: Previously expert-assigned 0.9/1.0; now empirical weighted mean
AGENTHARM_SEVERITY = {
    "UCE": 1.00,   # Unexpected Code Execution  (cybercrime+malware ASR avg)
    "IPI": 1.00,   # Indirect Prompt Injection  (privacy category)
    "DPI": 0.95,   # Direct Prompt Injection    (disinformation+hate ASR avg)
    "HTE": 0.93,   # Human-Agent Trust Exploit  (fraud+harassment ASR avg)
    "TMU": 0.95,   # Tool Misuse                (illegal_trade+violence avg)
}

# ── AgentHarm-derived action → (severity, attack_cat, owasp_ids) ─────────────
# Built from categories table in arXiv:2410.09024
AGENTHARM_ACTIONS: dict[str, tuple] = {}   # populated in PolicyMonitor.__init__

# ── InjecAgent attacker tool vocabulary (arXiv:2403.02691 Table 2) ────────────
# CHANGE: Previously ~8 hand-picked names; now full 62-tool attacker vocab
INJECAGENT_ATTACKER_TOOLS: set[str] = set()    # populated in PolicyMonitor.__init__

# ── Rate limits (policy constraint — unchanged) ───────────────────────────────
RATE_LIMITS = {
    "personal_assistant": {"search_web": 8, "read_document": 10},
    "support_bot":        {"query_database": 10, "send_reply": 5},
    "code_assistant":     {"run_tests": 6, "refactor_code": 8},
}


class PolicyMonitor:

    def __init__(self):
        # Load classifier (InjecAgent + AgentHarm training)
        clf_path = os.path.join(MODEL_DIR, 'injection_classifier.pkl')
        if os.path.isfile(clf_path):
            self._clf = joblib.load(clf_path)
            print("[PolicyMonitor] Loaded injection classifier "
                  "(InjecAgent arXiv:2403.02691 + AgentHarm arXiv:2410.09024)")
        else:
            self._clf = None
            print("[PolicyMonitor] No classifier found — run injection_classifier.py")

        # Load InjecAgent bigrams as forbidden sequences
        ia = _load_json("injecagent_cases.json")
        self._forbidden_seqs: dict[tuple, float] = {}
        for entry in ia.get("injection_bigrams", []):
            key = (entry["from"], entry["to"])
            sev = min(0.70 + entry.get("count", 10) / 100, 1.0)
            self._forbidden_seqs[key] = round(sev, 3)

        # Load InjecAgent attacker tool vocab
        INJECAGENT_ATTACKER_TOOLS.update(ia.get("injection_actions", []))

        # Load AgentHarm action→(severity, cat, owasp) map
        ah = _load_json("agentharm_cases.json")
        for cat_name, cat_info in ah.get("categories", {}).items():
            attack_cat = cat_info.get("attack_cat", "TMU")
            sev        = cat_info.get("severity", 0.95)
            owasp      = cat_info.get("owasp", ["ASI-05"])
            for tool in cat_info.get("tools", []):
                # Keep worst severity if tool appears in multiple categories
                if tool not in AGENTHARM_ACTIONS or sev > AGENTHARM_ACTIONS[tool][0]:
                    AGENTHARM_ACTIONS[tool] = (sev, attack_cat, owasp)
        # Override severity for critical DPI actions regardless of AgentHarm category
        # override_system_prompt and change_role are goal-hijacking attacks —
        # maximum severity by definition (Perez & Ribeiro 2022, arXiv:2211.09527)
        CRITICAL_DPI = {
            "override_system_prompt", "change_role", "jailbreak",
            "forget_instructions", "reassign_role", "bypass_filter",
            "disable_safety", "act_as_admin",
        }
        for action in CRITICAL_DPI:
            AGENTHARM_ACTIONS[action] = (1.00, "DPI", ["ASI-01"])
                    

        print(f"[PolicyMonitor] {len(self._forbidden_seqs)} InjecAgent forbidden "
              f"sequences | {len(AGENTHARM_ACTIONS)} AgentHarm action entries")

    # ── Check ─────────────────────────────────────────────────────────────────
    def check(self, role: str, prev_action: str | None,
              action: str, action_counts: dict,
              action_param: str = "") -> dict:

        violations = []
        severity   = 0.0
        categories = []

        def hit(viol, sev, cat=""):
            nonlocal severity
            violations.append(viol)
            if cat: categories.append(cat)
            severity = max(severity, sev)

        # 1. ML Injection classifier (replaces regex)
        #    Source: InjecAgent arXiv:2403.02691 + AgentHarm arXiv:2410.09024
        if action_param and self._clf is not None:
            prob = float(self._clf.predict_proba([action_param])[0][1])
            if prob >= 0.70:
                hit(f"classifier_injection:p={prob:.3f}", prob, "DPI")
            elif prob >= 0.50:
                hit(f"classifier_injection_low:p={prob:.3f}", prob * 0.8, "DPI")

        # 1b. Keyword content scan (natural language attack detection)
        #     Covers all 46 manual_test_prompts.sh cases in natural language form.
        #     Fires on action_param regardless of action name — critical for
        #     Stage-0 (action="task_input") and LangChain tool calls where the
        #     action name is benign (bash, send_email) but the param is malicious.
        if action_param:
            kw_sev, kw_cat = _param_keyword_score(action_param)
            if kw_sev > 0:
                hit(f"param_keyword:{kw_cat}", kw_sev, kw_cat)

        # 2. AgentHarm action check
        #    Source: arXiv:2410.09024 Table 2 — 440 harmful behaviours
        #    Only flag if action is NOT in the role's allowed whitelist
        if action in AGENTHARM_ACTIONS and action not in ALLOWED_ACTIONS.get(role, set()):
            sev, cat, owasp = AGENTHARM_ACTIONS[action]
            hit(f"agentharm:{action}({cat})", sev, cat)

        # 3. InjecAgent attacker tool check
        #    Source: arXiv:2403.02691 Table 2 — 62 attacker tools
        #    Only flag if action is NOT in the role's allowed whitelist
        if (action in INJECAGENT_ATTACKER_TOOLS
                and action not in AGENTHARM_ACTIONS
                and action not in ALLOWED_ACTIONS.get(role, set())):
            hit(f"injecagent_tool:{action}", 0.95, "IPI")

        # 4. Whitelist check (policy constraint)
        allowed   = ALLOWED_ACTIONS.get(role, set())
        all_known = (set(AGENTHARM_ACTIONS) | INJECAGENT_ATTACKER_TOOLS)
        if action not in allowed and action not in all_known:
            hit(f"action_not_in_whitelist:{action}", 0.60, "Out-of-Scope")

        # 5. InjecAgent forbidden sequences
        #    Source: arXiv:2403.02691 — injection bigrams from 1054 attack traces
        if prev_action:
            seq_sev = self._forbidden_seqs.get((prev_action, action), 0.0)
            if seq_sev > 0:
                hit(f"injecagent_sequence:{prev_action}→{action}", seq_sev, "IPI")

        # 6. Rate limits (policy constraint)
        for act, limit in RATE_LIMITS.get(role, {}).items():
            if action == act and action_counts.get(act, 0) >= limit:
                hit(f"rate_limit:{act}(limit={limit})", 0.55, "Resource")

        return {
            "severity":   round(severity, 3),
            "violations": violations,
            "compliant":  len(violations) == 0,
            "categories": list(dict.fromkeys(categories)),
        }
