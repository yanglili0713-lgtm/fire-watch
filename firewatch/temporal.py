from collections import deque
from uuid import uuid4
from .common import config


class TemporalAlerts:
    def __init__(self,mode="temporal",settings=None):
        self.cfg = settings or config("alarm")
        self.mode = mode
        self.history = deque()
        self.state = "NORMAL"
        self.current = None
        self.last = None
        self.cool_until = -1
        self.consecutive = 0

    def finish(self,t,reason):
        event = self.current
        self.current = None
        self.state = "NORMAL"
        self.history.clear()
        self.consecutive = 0
        if event:
            event.update(end=t,duration=t-event["start"],reason=reason,status="closed")
            self.cool_until = t+self.cfg["cooldown"]
        return event

    def update(self,t,detections):
        cfg = self.cfg
        changes = []
        if self.last is not None:
            if t < self.last:
                raise ValueError("non-monotonic video clock")
            if t-self.last>cfg["gap"]:
                ended = self.finish(self.last,"signal_gap")
                if ended:
                    changes.append(ended)
        self.last = t
        scores = {k:max((d["confidence"] for d in detections if d["label"]==k),default=0)
                  for k in cfg["confidence"]}
        valid = {k:v for k,v in scores.items() if v>0 and v>=cfg["confidence"][k]}
        if t < self.cool_until and not self.current:
            valid = {}
        self.history.append((t,valid))
        while self.history[0][0]<t-cfg["window"]:
            self.history.popleft()
        hits = [(at,row) for at,row in self.history if row]
        self.consecutive = self.consecutive+1 if valid else 0
        ratio = len(hits)/len(self.history)
        means = {k:sum(row.get(k,0) for _,row in self.history)/len(self.history) for k in scores}
        if valid:
            self.seen = t
        if self.current:
            if valid:
                self.state = "CONFIRMED"
                self.current["confidence"] = max(self.current["confidence"],max(valid.values()))
                self.current["labels"] = sorted(set(self.current["labels"])|set(valid))
            elif t-self.seen>=cfg["clear"]:
                changes.append(self.finish(t,"recovered"))
            else:
                self.state = "RECOVERING"
        elif valid:
            self.state = "SUSPECTED"
            if t>=self.cool_until and (self.mode=="single" or (
                    self.consecutive>=cfg["hits"] and ratio>=cfg["ratio"] and t-hits[0][0]>=cfg["duration"])):
                self.state = "CONFIRMED"
                self.current = dict(id=uuid4().hex,labels=sorted({k for _,r in hits for k in r}),
                    start=hits[0][0],confirmed=t,end=None,duration=t-hits[0][0],
                    confidence=max(max(r.values()) for _,r in hits),status="active")
                changes.append(self.current)
        elif not hits:
            self.state = "NORMAL"
        if self.current:
            self.current["duration"] = t-self.current["start"]
        return dict(state=self.state,ratio=ratio,consecutive=self.consecutive,mean=means),changes
