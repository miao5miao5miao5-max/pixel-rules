"""Round 1: do not treat a missing line as affirmative dog evidence."""
import v3,v11
def classify(rgb):
    t=v11.classify(rgb)
    silent=not t["across"]
    return dict(silent=silent,score=t["score"],prediction=v3.classify(rgb)["prediction"] if silent else t["prediction"])
