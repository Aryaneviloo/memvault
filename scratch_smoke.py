import os

if os.path.exists("/tmp/smoke.db"):
    os.remove("/tmp/smoke.db")

from memvault import MemVault

mv = MemVault(db_path="/tmp/smoke.db")

item = mv.remember("I like rust", user_id="u1")
print("stored:", item.id)

got = mv.get(item.id)
assert got is not None, "get returned None"
assert got.content == "I like rust", f"content mismatch: {got.content!r}"
assert got.id == item.id, "id mismatch"

recent = mv.recent("u1")
assert len(recent) == 1, f"expected 1 recent, got {len(recent)}"
assert recent[0].id == item.id, "recent returned the wrong item"

print("block 1 passed")

# --- block 2 ---
results = mv.recall("what language do I like", user_id="u1")
assert len(results) >= 1, "recall found nothing"
print("top score:", results[0].final_score)
assert results[0].item.id == item.id, "wrong item on top"

before = mv.get(item.id)
after = mv.reinforce(item.id)
print("BEFORE:", before.importance)
print("AFTER: ", after.importance)

ok = mv.forget(item.id)
assert ok is True, "forget returned False"
print("get after forget:", mv.get(item.id))
print("recall after forget:", len(mv.recall("what language do I like", user_id="u1")))
print("recent after forget:", len(mv.recent("u1")))

# --- block 3 ---
mv.remember("I like rust", user_id="u2", namespace="work")
mv.remember("I enjoy rust programming", user_id="u2", namespace="work")
mv.remember("My cat is named Luna", user_id="u2", namespace="home")

ns = mv.list_namespaces("u2")
print("namespaces:", ns)
assert set(ns) == {"work", "home"}, f"bad namespaces: {ns}"

res = mv.consolidate("u2", namespace="work", similarity_threshold=0.8)
print("consolidate:", res)
print("work after consolidate:", [m.content for m in mv.recent("u2", namespace="work")])

n = mv.decay("u2", namespace="home")
print("decayed:", n)

from memvault import RuleBasedExtractor

facts = mv.ingest(
    [{"role": "user", "content": "My name is Sam and I live in Pune."}],
    user_id="u3",
    extractor=RuleBasedExtractor(),
)
print("ingested:", [f.content for f in facts])

# --- block 4 ---
r = mv.recall("rust", user_id="u2", namespace="work")
print("recall consolidated:", len(r), [x.item.content for x in r])

def attempt(label, fn):
    try:
        out = fn()
        print(f"{label}: OK ->", str(out)[:100])
    except Exception as e:
        print(f"{label}: {type(e).__name__}: {str(e)[:100]}")

attempt("empty content", lambda: mv.remember("", user_id="u1"))
attempt("get fake id", lambda: mv.get("fake-id"))
attempt("forget fake id", lambda: mv.forget("fake-id"))
attempt("reinforce fake id", lambda: mv.reinforce("fake-id"))
attempt("recall unknown user", lambda: mv.recall("x", user_id="nobody"))
attempt("importance 5.0", lambda: mv.remember("x", user_id="u1", importance=5.0))
attempt("top_k=0", lambda: mv.recall("x", user_id="u1", top_k=0))
attempt("top_k=-1", lambda: mv.recall("x", user_id="u1", top_k=-1))