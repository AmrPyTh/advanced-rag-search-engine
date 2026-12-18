from __future__ import annotations
import json
class StrictJsonError(ValueError): pass
MAX_RESPONSE_CHARS=1_000_000;MAX_NESTING_DEPTH=64
def _pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise StrictJsonError(f"duplicate object key: {key}")
        result[key]=value
    return result
def _constant(value): raise StrictJsonError(f"non-standard numeric constant: {value}")
def _depth(value,level=0):
    if level>MAX_NESTING_DEPTH: raise StrictJsonError("response nesting exceeds safeguard")
    if isinstance(value,dict):
        for item in value.values():_depth(item,level+1)
    elif isinstance(value,list):
        for item in value:_depth(item,level+1)
def parse_strict_json_object(text:str)->dict:
    if not isinstance(text,str) or not text: raise StrictJsonError("response text is empty or invalid")
    if len(text)>MAX_RESPONSE_CHARS: raise StrictJsonError("response exceeds application safeguard")
    try: value=json.loads(text,object_pairs_hook=_pairs,parse_constant=_constant)
    except StrictJsonError: raise
    except json.JSONDecodeError as exc: raise StrictJsonError("response is not one strict JSON value") from exc
    if not isinstance(value,dict): raise StrictJsonError("top-level response must be an object")
    _depth(value);return value
