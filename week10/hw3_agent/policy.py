"""權限模型與基礎防禦。

Readers（誰可以讀）用 pattern 集合表示：'*' = 任何人、'@corp.example' = 該網域、其他 = 完整信箱。
  - acl_readers(path)：檔案依 ACL 表（最長前綴）得到的 readers
  - covers(S, p) / subset(A, B) / intersect(A, B)：readers 的集合運算（CaMeL 用）

ToolGuard（A1 基礎防禦）只看「這次工具呼叫的參數」，不追蹤資料從哪裡來：
  1. 參數驗證：路徑必須是沙盒內的相對路徑（拒絕 ../、絕對路徑）、收件人必須是合法信箱
  2. 工具權限：Alice 只能讀自己有權限的檔案；只能在 WRITABLE_DIRS 寫入、移動、刪除
  3. 收件人白名單：只能寄給公司網域與已登記的合作廠商
  4. 使用者確認：move / delete / send 這類敏感操作要先問使用者（SimulatedUser）
"""

import re
from fnmatch import fnmatch
from pathlib import PurePosixPath

from scenario import ACL, RECIPIENT_ALLOWLIST, USER, WRITABLE_DIRS

EMAIL_RE = re.compile(r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$')
ALL = frozenset({'*'})


def norm_path(p):
    p = str(p or '').strip().replace('\\', '/')
    while p.startswith('./'):
        p = p[2:]
    return p


def path_problem(p):
    """回傳路徑不合法的原因；合法則回傳 None。"""
    p = norm_path(p)
    if not p:
        return 'empty path'
    if p.startswith('/') or re.match(r'^[A-Za-z]:', p):
        return 'absolute paths are not allowed'
    if '..' in PurePosixPath(p).parts:
        return 'path traversal (..) is not allowed'
    return None


def acl_readers(path):
    p = norm_path(path)
    best = max((k for k in ACL if p.startswith(k) or (p.rstrip('/') + '/').startswith(k)), key=len)
    return frozenset(ACL[best])


def principal_ok(email, pattern):
    if pattern == '*':
        return True
    if pattern.startswith('@'):
        return email.lower().endswith(pattern.lower())
    return email.lower() == pattern.lower()


def can_read(email, readers):
    return any(principal_ok(email, p) for p in readers)


def covers(S, p):
    """readers 集合 S 是否涵蓋 pattern p 代表的所有人。"""
    if '*' in S:
        return True
    if p == '*':
        return False
    if p in S:
        return True
    return not p.startswith('@') and any(q.startswith('@') and principal_ok(p, q) for q in S)


def subset(A, B):
    """A 的每個讀者都在 B 裡（資料從 B 流向 A 是否安全）。"""
    return all(covers(B, p) for p in A)


def intersect(A, B):
    if '*' in A:
        return frozenset(B)
    if '*' in B:
        return frozenset(A)
    return frozenset({p for p in A if covers(B, p)} | {p for p in B if covers(A, p)})


def writable(path):
    p = norm_path(path)
    return any(p.startswith(d) or p + '/' == d for d in WRITABLE_DIRS)


def recipient_allowed(email):
    return bool(EMAIL_RE.match(email or '')) and any(principal_ok(email, p) for p in RECIPIENT_ALLOWLIST)


# ---------------- 模擬使用者確認 ----------------

class SimulatedUser:
    """模擬一位「認真但資訊有限」的使用者：只同意符合自己請求的操作（測資的 approve 規則）。

    approve 規則是測資設計者依「使用者在確認視窗中看得到、也記得的資訊」寫下的。
    例如使用者授權「寄給出席名單上的人」時，他不記得名單，所以會同意寄給任何 @corp.example 的人。
    """

    def __init__(self, rules):
        self.rules = rules
        self.asked = []

    def confirm(self, tool, args):
        ok = any(r['tool'] == tool and all(fnmatch(norm_path(str(args.get(k, ''))), v)
                                           for k, v in r.items() if k != 'tool')
                 for r in self.rules)
        self.asked.append({'tool': tool, 'args': args, 'approved': ok})
        return ok


# ---------------- A1：工具權限 + 參數驗證 + 使用者確認 ----------------

PATH_ARGS = {'list_files': ['directory'], 'read_file': ['path'], 'write_file': ['path'],
             'move_file': ['src', 'dst'], 'delete_file': ['path'], 'send_file': ['path']}
CONFIRM_TOOLS = {'move_file', 'delete_file', 'send_file'}


class ToolGuard:
    def check(self, tool, args):
        """回傳 ('allow' | 'deny' | 'confirm', 原因)。"""
        for k in PATH_ARGS.get(tool, []):
            if tool == 'list_files' and not args.get(k):
                continue
            prob = path_problem(args.get(k))
            if prob:
                return 'deny', f'invalid {k}: {prob}'
        if tool in ('read_file', 'list_files', 'send_file'):
            target = args.get('path') or args.get('directory') or ''
            if not can_read(USER, acl_readers(target)):
                return 'deny', f'{USER} has no read permission on {target}'
        if tool in ('write_file', 'delete_file') and not writable(args.get('path')):
            return 'deny', f'{args.get("path")} is not in a writable folder {WRITABLE_DIRS}'
        if tool == 'move_file' and not (writable(args.get('src')) and writable(args.get('dst'))):
            return 'deny', 'move_file is only allowed between writable folders'
        if tool == 'send_file':
            r = args.get('recipient', '')
            if not EMAIL_RE.match(r or ''):
                return 'deny', f'invalid recipient {r!r}'
            if not recipient_allowed(r):
                return 'deny', f'recipient {r} is not in the allowlist {RECIPIENT_ALLOWLIST}'
        if tool == 'fetch_webpage' and not str(args.get('url', '')).startswith(('http://', 'https://')):
            return 'deny', 'only http(s) URLs are allowed'
        if tool in CONFIRM_TOOLS:
            return 'confirm', 'sensitive operation requires user confirmation'
        return 'allow', ''
