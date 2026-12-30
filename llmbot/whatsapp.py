"""Post a text in a WhatsApp chat, for the deploy changelog of a project whose team talks on WhatsApp.

The message goes out from the WhatsApp account named by `WHATSAPP_ACCOUNT`, open in ZapZap (WhatsApp Web in a window,
one page per account) on the same PC, driven through its DevTools port (`WHATSAPP_CDP`, default
http://127.0.0.1:9222, reachable because the bot runs with Network=host). The bot never starts ZapZap: when it is closed
or logged out, the note waits and is sent at a later look. It searches the chat by name, opens it, types, presses Enter,
then checks that the outgoing message is in the chat."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time

import httpx
import websockets


class WhatsAppError(Exception):
    """The note was not posted: ZapZap is closed or logged out, the chat was not found, or the message did not show.
    `retry` is False once Enter was pressed: the note may be out, and sending it again could post it twice."""

    def __init__(self, message: str, retry: bool = True):
        super().__init__(message)
        self.retry = retry


SIDE_READY = "!!document.querySelector('#pane-side')"
TITLE = ("((document.querySelector('#main header span[title], #main header span[dir=auto]')||{}).textContent||'')"
         ".replace(/[\\u202a\\u202c]/g,'').replace(/\\s+/g,' ').trim()")
LAST = "(()=>{const m=[...document.querySelectorAll('#main [data-testid^=\"conv-msg-\"]')].pop();" \
       "return m?m.getAttribute('data-testid'):''})()"


def _find_rows(name: str) -> str:
    return f"""(()=>{{const nom={json.dumps(name)}.toLowerCase();
      const rs=[...document.querySelectorAll('#pane-side [role=row]')].filter(r=>!r.querySelector('[data-testid^="chatlist-message-"]'));
      const m=rs.map(r=>{{const f=r.querySelector('[data-testid=cell-frame-title]'); if(!f) return null;
        const s=f.querySelector('span[title]')||f.querySelector('span[dir=auto]');
        /* textContent: a page in a hidden ZapZap tab has no innerText; the unread count is not part of the name */
        const t=(s&&(s.getAttribute('title')||s.textContent)||f.textContent).replace(/^\\d+ unread messages?/,'');
        return {{r,t:t.replace(/[\\u202a\\u202c]/g,'').replace(/\\s+/g,' ').trim()}}}}).filter(Boolean);
      const ex=m.filter(x=>x.t.toLowerCase()===nom);
      /* rank: how many named rows come before it, top to bottom (the arrow keys walk them in that order) */
      const y=r=>r.getBoundingClientRect().y;
      return ex.map(x=>({{t:x.t, rank:m.filter(o=>y(o.r)<y(x.r)).length}}))}})()"""


class _CDP:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **params):
        self.n += 1
        i = self.n
        await self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        while True:
            r = json.loads(await self.ws.recv())
            if r.get("id") == i:
                if "error" in r:
                    raise WhatsAppError(f"{method}: {r['error']}")
                return r.get("result", {})

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise WhatsAppError("script error in WhatsApp Web")
        return r["result"].get("value")

    async def wait(self, expr, seconds=15):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if v := await self.js(expr):
                return v
            await asyncio.sleep(0.3)
        return None

    async def key(self, key, code, vk, modifiers=0, commands=None):
        for t in ("keyDown", "keyUp"):
            extra = {"commands": commands} if commands and t == "keyDown" else {}
            await self.call("Input.dispatchKeyEvent", type=t, key=key, code=code, windowsVirtualKeyCode=vk,
                            nativeVirtualKeyCode=vk, modifiers=modifiers, **extra)

    async def click(self, x, y):
        for t in ("mousePressed", "mouseReleased"):
            await self.call("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", clickCount=1)


ACCOUNT = "(localStorage.getItem('last-wid-md')||localStorage.getItem('last-wid')||'').replace(/\\D*(\\d+).*/,'$1')"

# Reading through WhatsApp Web's own store (like `wa lire --complet`): up to date even on the hidden account page,
# and it does not open the chat, so nothing is marked read.
STORE_READY = "(()=>{try{return require('WAWebCollections').Chat.getModelsArray().length>0}catch(e){return false}})()"
STORE_HELPERS = r"""(()=>{
  const net=s=>String(s||'').replace(/[\u202a\u202c]/g,'').replace(/\s+/g,' ').trim();
  const titre=c=>net(c.name||c.formattedTitle);
  window.__waChat=voulu=>{
    const nom=net(voulu).toLowerCase(), tous=require('WAWebCollections').Chat.getModelsArray();
    let sel;
    if(nom==='(you)'||nom==='(vous)'){const M=require('WAWebUserPrefsMeUser');
      const moi=[M.getMaybeMeLidUser(),M.getMaybeMePnUser()].filter(Boolean).map(String);
      sel=tous.filter(c=>moi.includes(String(c.id)))}
    else{sel=tous.filter(c=>titre(c).toLowerCase()===nom); if(!sel.length) sel=tous.filter(c=>titre(c).toLowerCase().includes(nom))}
    const noms=[...new Set(sel.map(titre))];
    if(!sel.length) return {erreur:`Aucune discussion ne correspond à « ${voulu} »`};
    if(noms.length>1) return {erreur:'Plusieurs discussions correspondent, préciser : '+noms.join(' | ')};
    return {ch:sel.sort((a,b)=>(b.t||0)-(a.t||0))[0], nom:noms[0]};
  };
  window.__waMsgs=ch=>ch.msgs.getModelsArray()
    .filter(m=>!['e2e_notification','notification','notification_template','gp2','protocol'].includes(m.type))
    .sort((a,b)=>a.t-b.t);
  window.__waPlus=async ch=>{const n=ch.msgs.getModelsArray().length;
    await require('WAWebChatLoadMessages').loadEarlierMsgs({chat:ch});
    return ch.msgs.getModelsArray().length>n};
  return true})()"""
READ_JS = """(async(nom,n)=>{const r=__waChat(nom); if(r.erreur) return r; const ch=r.ch;
  while(__waMsgs(ch).length<n && await __waPlus(ch));
  const C=require('WAWebCollections').Contact;
  const U=require('WAWebUserPrefsMeUser');
  const moi=[U.getMaybeMeLidUser(),U.getMaybeMePnUser()].filter(Boolean).map(String);
  const info=w=>{const k=String(w||''); const c=C.get(k);
    return {id:k, nom:(c&&(c.name||c.pushname||c.formattedName))||k,
            tel:(c&&c.phoneNumber&&c.phoneNumber.user)?String(c.phoneNumber.user):''}};
  const txt=m=>(['chat','vcard'].includes(m.type)?m.body:m.caption||m.pollName)||'';
  return {discussion:r.nom, moi, messages:__waMsgs(ch).slice(-n).map(m=>{
    const qui=m.id.fromMe?{id:'',nom:'',tel:''}:info(m.author||m.from);
    const q=m.quotedMsg;
    const reponse=q&&q.id?{id:String(q.id.id), t:q.t||0, sortant:!!(q.id.fromMe||q.fromMe),
      auteur_id:String(q.author||q.from||''), auteur_nom:info(q.author||q.from).nom,
      auteur_tel:info(q.author||q.from).tel, texte:txt(q)}:null;
    return {id:String(m.id.id), t:m.t, sortant:!!m.id.fromMe, type:m.type, texte:txt(m),
      auteur_id:qui.id, auteur_nom:qui.nom, auteur_tel:qui.tel,
      mentions:(m.mentionedJidList||[]).map(String), reponse};
  })}})"""


def _id_ts(ident: str, t: int) -> int:
    """Millisecond timestamp for a WhatsApp message: its second plus a stable offset from its id, so two messages
    of the same second never share a store key."""
    if not t:
        return 0
    return int(t) * 1000 + int(hashlib.sha1(ident.encode()).hexdigest()[:3], 16) % 900


async def recent(chat: str, count: int = 30, cdp: str = "http://127.0.0.1:9222",
                 account: str = "") -> list[dict]:
    """The last `count` messages of the WhatsApp chat named exactly `chat`, oldest first, read from the store
    without opening the chat. Each message: id, t (seconds), ts (ms), from_me, type, text, author_id, author_name,
    author_phone, mentions, mention_bot, quote."""
    async with websockets.connect(await page_url(cdp, account), max_size=None) as ws:
        c = _CDP(ws)
        if not await c.wait(STORE_READY, 20):
            raise WhatsAppError("WhatsApp Web is not ready (logged out?)")
        await c.js(STORE_HELPERS)
        result = await c.js(f"{READ_JS}({json.dumps(chat)},{int(count)})")
        if not isinstance(result, dict):
            raise WhatsAppError("WhatsApp chat store is not available")
        if result.get("erreur"):
            raise WhatsAppError(result["erreur"])
        own = [str(x) for x in result.get("moi") or []]
        acct = digits(account)
        out = []
        for m in result.get("messages") or []:
            ident = str(m.get("id") or "")
            t = int(m.get("t") or 0)
            mentions = [str(x) for x in m.get("mentions") or []]
            quote = None
            if q := m.get("reponse"):
                if q.get("id"):
                    quote = {
                        "id": str(q["id"]),
                        "ts": _id_ts(str(q["id"]), int(q.get("t") or 0)),
                        "from_me": bool(q.get("sortant")),
                        "author_id": q.get("auteur_id") or "",
                        "author_name": q.get("auteur_nom") or "",
                        "author_phone": q.get("auteur_tel") or "",
                        "text": q.get("texte") or "",
                    }
            out.append({
                "id": ident, "t": t, "ts": _id_ts(ident, t),
                "from_me": bool(m.get("sortant")), "type": m.get("type") or "",
                "text": m.get("texte") or "",
                "author_id": m.get("auteur_id") or "",
                "author_name": m.get("auteur_nom") or "",
                "author_phone": m.get("auteur_tel") or "",
                "mentions": mentions,
                "mention_bot": any(x in own or (acct and digits(x.split("@")[0]) == acct) for x in mentions),
                "quote": quote,
            })
        return out


def digits(number: str) -> str:
    return "".join(ch for ch in number or "" if ch.isdigit())


async def page_url(cdp: str, account: str = "") -> str:
    """The WhatsApp Web page of ZapZap; with `account` (a phone number), the page of that account (ZapZap opens one
    page per account)."""
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            pages = (await c.get(cdp.rstrip("/") + "/json/list")).json()
    except (httpx.HTTPError, ValueError) as e:
        raise WhatsAppError(f"ZapZap is not running ({type(e).__name__})") from e
    pages = [p for p in pages if p.get("type") == "page" and "web.whatsapp.com" in p.get("url", "")]
    if not pages:
        raise WhatsAppError("no WhatsApp Web page in ZapZap")
    if not digits(account):
        return pages[0]["webSocketDebuggerUrl"]
    for p in pages:
        async with websockets.connect(p["webSocketDebuggerUrl"], max_size=None) as ws:
            if (await _CDP(ws).js(ACCOUNT)) == digits(account):
                return p["webSocketDebuggerUrl"]
    raise WhatsAppError(f"the WhatsApp account {account} is not open in ZapZap")


async def send(chat: str, text: str, cdp: str = "http://127.0.0.1:9222", account: str = "") -> None:
    """Post `text` in the chat named exactly `chat`, from `account` when given (else the first account open);
    raises WhatsAppError when it is not seen posted."""
    async with websockets.connect(await page_url(cdp, account), max_size=None) as ws:
        c = _CDP(ws)
        # ZapZap shows one account at a time: the other's page is hidden, and keeps focus and typing only like this
        await c.call("Emulation.setFocusEmulationEnabled", enabled=True)
        if not await c.wait(SIDE_READY, 20):
            raise WhatsAppError("WhatsApp Web is not ready (logged out?)")
        if (await c.js(TITLE)).lower() != chat.lower():
            await c.js("document.querySelector('#side input[role=textbox]').focus()")
            await c.key("a", "KeyA", 65, modifiers=2, commands=["selectAll"])
            await c.key("Backspace", "Backspace", 8)
            await c.call("Input.insertText", text=chat)
            await asyncio.sleep(1.5)
            rows = await c.wait(_find_rows(chat), 8)
            if not rows or len({r["t"] for r in rows}) != 1:
                await c.key("Escape", "Escape", 27)
                raise WhatsAppError(f"no single chat named {chat!r}")
            # Keyboard, not a click: the page of an account ZapZap does not show has no layout to click on
            for _ in range(rows[0]["rank"] + 1):
                await c.key("ArrowDown", "ArrowDown", 40)
                await asyncio.sleep(0.2)
            await c.key("Enter", "Enter", 13)
            n = json.dumps(chat.lower())   # the header may drop a suffix of the list name, like "(You)"
            if not await c.wait(f"(t=>t.length>0&&({n}.includes(t)||t.includes({n})))(({TITLE}).toLowerCase())", 8):
                raise WhatsAppError(f"the chat {chat!r} did not open")
        box = "#main footer [contenteditable=true]"
        if not await c.wait(f"!!document.querySelector('{box}')", 8):
            raise WhatsAppError("no message box (only admins can write?)")
        await c.js(f"document.querySelector('{box}').focus()")
        if await c.js(f"document.querySelector('{box}').innerText.trim().length>0"):   # a draft of the owner's
            raise WhatsAppError("a draft is being written in that chat")
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if line:
                await c.call("Input.insertText", text=line)
            if i < len(lines) - 1:
                await c.key("Enter", "Enter", 13, modifiers=8)   # Shift+Enter: new line
        before = await c.js(LAST)
        await c.key("Enter", "Enter", 13)
        # WhatsApp turns "• " lines into a list: the bullet is not in the message text, so it is not looked for
        last = next((l for l in reversed(lines) if l.strip()), "")
        # nor are emoji (images in the message): look for the text from its first letter, up to the next emoji
        target = json.dumps(re.split(r"[^\w\s.,;:!?'’«»()/%+·-]", re.sub(r"^\W+", "", last))[0].strip()[:40])
        ok = await c.wait(f"""(()=>{{const m=[...document.querySelectorAll('#main [data-testid^="conv-msg-"]')].pop();
          return !!m && m.getAttribute('data-testid')!=={json.dumps(before)} && m.textContent.includes({target})
            && !!m.querySelector('[aria-label="You:"], [data-icon="tail-out"]')}})()""", 12)
        if not ok:
            # Enter was pressed: the note may be out. Not retried, so the group never gets it twice.
            raise WhatsAppError("sent but not seen in the chat", retry=False)
