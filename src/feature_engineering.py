"""Extract structured information from job postings.

Public API:
    analyze_posting(title, description) -> dict with keys: role, skills, experience
"""

import re
from typing import Optional


# ---------- EXPERIENCE ----------

# Patterns ordered by specificity. More specific patterns are checked first
# so "5-7 years" is captured as a range, not as "5" via the plain pattern.
_EXP_PATTERNS = [
    (re.compile(r'(\d{1,2})\s*(?:[-–]|\s+to\s+)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b', re.I), 'range'),
    (re.compile(r'(\d{1,2})\s*\+\s*(?:years?|yrs?)\b', re.I), 'plus'),
    (re.compile(r'(\d{1,2})\s+or\s+more\s+(?:years?|yrs?)\b', re.I), 'plus'),
    (re.compile(r'(?:minimum|at\s*least|min\.?)\s*(?:of\s+)?(\d{1,2})\s*(?:years?|yrs?)\b', re.I), 'plus'),
    (re.compile(r'(\d{1,2})\s*(?:years?|yrs?)\b', re.I), 'exact'),
]

# Reject matches that look like company history, age, or unrelated time references.
_NEGATIVE_CONTEXT = re.compile(
    r'\b(age|aged|fiscal|calendar|combined|since|established|founded|'
    r'over\s+\d+\s*years?|providing|tenure|ago|per\s*year|/\s*year|'
    r'within\s+each\s+year|first\s+\w+\s+years?|throughout\s+the\s+year)\b',
    re.I,
)

# Require an experience-context keyword nearby — this is the candidate-side signal.
_POSITIVE_CONTEXT = re.compile(
    r'\b(experience|exp\.?|professional|industry|hands[\s\-]*on|'
    r'related|relevant|background|track\s+record|working|work)\b',
    re.I,
)

_PATTERN_PRIORITY = {'range': 0, 'plus': 1, 'exact': 2}


def _extract_years(text: str):
    candidates = []
    for pattern, kind in _EXP_PATTERNS:
        for m in pattern.finditer(text):
            start, end = m.span()
            window = text[max(0, start - 60): min(len(text), end + 60)]
            if _NEGATIVE_CONTEXT.search(window):
                continue
            if not _POSITIVE_CONTEXT.search(window):
                continue

            if kind == 'range':
                lo, hi = int(m.group(1)), int(m.group(2))
                if lo > hi or hi > 50 or lo == 0:
                    continue
                candidates.append((_PATTERN_PRIORITY[kind], start, lo, hi, m.group(0)))
            elif kind == 'plus':
                n = int(m.group(1))
                if n > 50:
                    continue
                candidates.append((_PATTERN_PRIORITY[kind], start, n, None, m.group(0)))
            else:
                n = int(m.group(1))
                if n > 50 or n == 0:
                    continue
                candidates.append((_PATTERN_PRIORITY[kind], start, n, n, m.group(0)))

    if not candidates:
        return None, None, None

    candidates.sort(key=lambda x: (x[0], x[1]))
    _, _, lo, hi, raw = candidates[0]
    return lo, hi, raw


_SENIORITY_KEYWORDS = [
    (re.compile(r'\b(c\-?level|chief|cto|ceo|cfo|coo|cio|cmo)\b', re.I), 'executive'),
    (re.compile(r'\b(vp|vice\s*president|head\s+of)\b', re.I), 'executive'),
    (re.compile(r'\b(director)\b', re.I), 'director'),
    (re.compile(r'\b(principal|staff)\b', re.I), 'principal'),
    (re.compile(r'\b(senior|sr\.?|lead)\b', re.I), 'senior'),
    (re.compile(r'\b(mid[\s\-]*level|intermediate)\b', re.I), 'mid'),
    (re.compile(r'\b(junior|jr\.?|entry[\s\-]*level)\b', re.I), 'junior'),
    (re.compile(r'\b(intern|internship|trainee)\b', re.I), 'intern'),
]


def _seniority_from_text(text: str) -> Optional[str]:
    for pattern, label in _SENIORITY_KEYWORDS:
        if pattern.search(text):
            return label
    return None


def _seniority_from_years(min_years: Optional[int]) -> Optional[str]:
    if min_years is None:
        return None
    if min_years <= 2:
        return 'junior'
    if min_years <= 5:
        return 'mid'
    if min_years <= 8:
        return 'senior'
    return 'principal'


def extract_experience(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {'min_years': None, 'max_years': None, 'seniority': None, 'raw_match': None}

    min_years, max_years, raw_match = _extract_years(text)
    seniority = _seniority_from_text(text) or _seniority_from_years(min_years)

    return {
        'min_years': min_years,
        'max_years': max_years,
        'seniority': seniority,
        'raw_match': raw_match,
    }


# ---------- SKILLS ----------

TECH_SKILLS = {
    'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby', 'go', 'rust',
    'php', 'swift', 'kotlin', 'scala', 'r', 'matlab', 'sql', 'nosql', 'bash', 'shell',
    'html', 'css', 'sass',
    'react', 'angular', 'vue', 'node.js', 'nodejs', 'django', 'flask', 'fastapi',
    'spring', 'rails', '.net', 'asp.net', 'express', 'next.js', 'nuxt', 'svelte',
    'pandas', 'numpy', 'scikit-learn', 'sklearn', 'tensorflow', 'pytorch', 'keras',
    'spark', 'hadoop', 'kafka', 'airflow', 'dbt', 'tableau', 'power bi', 'looker',
    'jupyter', 'matplotlib', 'seaborn', 'plotly',
    'aws', 'azure', 'gcp', 'google cloud', 'docker', 'kubernetes', 'terraform',
    'ansible', 'jenkins', 'gitlab', 'github actions', 'circleci', 'helm',
    'postgresql', 'postgres', 'mysql', 'mongodb', 'redis', 'elasticsearch',
    'cassandra', 'dynamodb', 'snowflake', 'bigquery', 'redshift', 'databricks',
    'git', 'jira', 'confluence', 'slack', 'figma', 'sketch', 'photoshop',
    'illustrator', 'indesign', 'excel', 'powerpoint', 'salesforce', 'sap',
    'oracle', 'workday', 'hubspot', 'autocad', 'solidworks',
    'rest', 'graphql', 'api', 'microservices', 'ci/cd', 'agile', 'scrum', 'kanban',
    'tdd', 'machine learning', 'deep learning', 'nlp', 'computer vision',
    'data science', 'data engineering', 'devops', 'cybersecurity', 'etl',
    'linux', 'unix', 'windows', 'macos',
}

SOFT_SKILLS = {
    'communication', 'leadership', 'teamwork', 'problem solving', 'problem-solving',
    'critical thinking', 'time management', 'organization', 'collaboration',
    'creativity', 'adaptability', 'flexibility', 'attention to detail',
    'analytical thinking', 'interpersonal', 'negotiation', 'presentation',
    'mentoring', 'coaching', 'project management', 'self-motivated', 'proactive',
    'detail-oriented', 'multitasking', 'decision making', 'conflict resolution',
    'emotional intelligence', 'public speaking', 'written communication',
    'verbal communication', 'customer service',
}


def _skill_in_text(skill: str, text_lower: str) -> bool:
    # Skills with special chars (.+/#) need looser word boundaries
    # since \b doesn't treat these as word characters.
    if any(c in skill for c in '.+#/'):
        pattern = r'(?:^|[\s,;:()\[\]])' + re.escape(skill) + r'(?:[\s,;:()\[\]]|$)'
    else:
        pattern = r'\b' + re.escape(skill) + r'\b'
    return bool(re.search(pattern, text_lower))


def extract_skills(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {'technical': [], 'soft': []}

    text_lower = text.lower()
    technical = sorted({s for s in TECH_SKILLS if _skill_in_text(s, text_lower)})
    soft = sorted({s for s in SOFT_SKILLS if _skill_in_text(s, text_lower)})
    return {'technical': technical, 'soft': soft}


# ---------- ROLE NORMALIZATION ----------

# Ordered: longer/more specific titles first so "machine learning engineer"
# wins over "engineer" when both could match.
BASE_TITLES = [
    'machine learning engineer', 'data scientist', 'data engineer', 'data analyst',
    'software engineer', 'software developer', 'backend engineer', 'frontend engineer',
    'full stack engineer', 'fullstack engineer', 'mobile engineer', 'ios engineer',
    'android engineer', 'devops engineer', 'site reliability engineer',
    'security engineer', 'platform engineer', 'qa engineer', 'test engineer',
    'product manager', 'project manager', 'program manager', 'product designer',
    'ux designer', 'ui designer', 'graphic designer', 'web developer',
    'business analyst', 'financial analyst', 'systems analyst',
    'marketing manager', 'sales manager', 'account manager', 'account executive',
    'customer success manager', 'operations manager', 'hr manager',
    'recruiter', 'talent acquisition specialist',
    'accountant', 'controller', 'auditor', 'bookkeeper',
    'registered nurse', 'nurse practitioner', 'nurse', 'physician', 'therapist',
    'medical assistant', 'dental assistant',
    'teacher', 'instructor', 'professor', 'tutor',
    'attorney', 'paralegal', 'legal counsel',
    'mechanical engineer', 'electrical engineer', 'civil engineer', 'chemical engineer',
    'architect', 'designer', 'engineer', 'developer', 'analyst',
    'manager', 'coordinator', 'specialist', 'consultant', 'director',
    'administrator', 'representative', 'associate', 'assistant', 'technician',
    'driver', 'cashier', 'server', 'cook', 'chef',
]

_SENIORITY_TOKEN = re.compile(
    r'\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|chief|head|vp|'
    r'vice\s+president|director|associate|assistant|entry[\s\-]*level|'
    r'mid[\s\-]*level|intermediate|intern|trainee)\b\.?',
    re.I,
)


def _normalize_seniority_token(tok: str) -> str:
    t = re.sub(r'\s+', ' ', tok.lower().strip('.').strip())
    if t in {'sr', 'senior', 'lead'}:
        return 'senior'
    if t in {'jr', 'junior'} or 'entry' in t:
        return 'junior'
    if t in {'principal', 'staff'}:
        return 'principal'
    if t in {'chief', 'head', 'vp', 'vice president'}:
        return 'executive'
    if t == 'director':
        return 'director'
    if t in {'associate', 'assistant'} or 'mid' in t or t == 'intermediate':
        return 'mid'
    if t in {'intern', 'trainee'}:
        return 'intern'
    return t


def normalize_role(title: str) -> dict:
    if not isinstance(title, str) or not title.strip():
        return {'normalized_title': None, 'seniority': None, 'original_title': title}

    original = title.strip()
    cleaned = original.lower()

    cleaned = re.sub(r'[\(\[].*?[\)\]]', ' ', cleaned)
    cleaned = re.sub(r'[-–—|/]\s*(remote|hybrid|onsite|on[\-\s]site).*$', ' ', cleaned)
    cleaned = re.sub(r'#\s*\d+|\b\d{3,}\b', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    seniority = None
    sm = _SENIORITY_TOKEN.search(cleaned)
    if sm:
        seniority = _normalize_seniority_token(sm.group(1))

    cleaned_no_seniority = _SENIORITY_TOKEN.sub(' ', cleaned)
    cleaned_no_seniority = re.sub(r'\s+', ' ', cleaned_no_seniority).strip()

    matched = None
    for base in BASE_TITLES:
        if re.search(r'\b' + re.escape(base) + r'\b', cleaned_no_seniority):
            matched = base
            break

    return {
        'normalized_title': matched if matched else (cleaned_no_seniority or None),
        'seniority': seniority,
        'original_title': original,
    }


# ---------- ORCHESTRATOR ----------

def analyze_posting(title: str, description: str) -> dict:
    role = normalize_role(title)
    skills = extract_skills(description)
    experience = extract_experience(description)

    if not role['seniority'] and experience.get('seniority'):
        role['seniority'] = experience['seniority']

    return {
        'role': {
            'original_title': role['original_title'],
            'normalized_title': role['normalized_title'],
            'seniority': role['seniority'],
        },
        'skills': {
            'technical': skills['technical'],
            'soft': skills['soft'],
        },
        'experience': {
            'min_years': experience['min_years'],
            'max_years': experience['max_years'],
            'raw_match': experience['raw_match'],
        },
    }
