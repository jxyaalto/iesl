"""Standard asynchronous JSON messages; no synchronous cross-thread proxies."""
import json
import traceback
from polyscript import xworker


def on_message(event):
    try:
        message = json.loads(event.data)
    except Exception:
        return
    if not isinstance(message,dict) or message.get('channel') != 'esl-v3':
        return
    try:
        from browser_api import call
        payload = call(message['payload'])
    except Exception:
        payload = json.dumps(dict(ok=False,error=traceback.format_exc()))
    xworker.postMessage(json.dumps(dict(channel='esl-v3',id=message.get('id'),payload=payload)))


xworker.onmessage = on_message
