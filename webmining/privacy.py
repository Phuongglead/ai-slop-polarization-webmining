"""Pseudonymise ordinary accounts before showing results.

Thread owners (influencers and authors whose public posts we crawled) keep their handles.
Every other account is shown as a stable pseudonym, because an "AI-like" score from a detector
is not proof and should not be attached to a private person's name in reports or demos.
"""
import hashlib


def pseudonym(user: str) -> str:
    return "user_" + hashlib.sha1(user.lower().encode("utf-8")).hexdigest()[:6]


def make_anon(public: set):
    public = {p.lower() for p in public}

    def anon(user):
        if not isinstance(user, str) or user.lower() in public:
            return user
        return pseudonym(user)
    return anon


def thread_owners(con) -> set:
    return {i for (i,) in con.execute("SELECT DISTINCT lower(influencer) FROM tweets")}
