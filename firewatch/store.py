from datetime import datetime
from sqlalchemy import create_engine, MetaData, Table, Column, String, JSON, select, func
from sqlalchemy.dialects.sqlite import insert


class Store:
    def __init__(self,path):
        self.engine = create_engine("sqlite:///"+path.as_posix(),connect_args={"timeout":15,"check_same_thread":False})
        meta = MetaData()
        self.tables = {k:Table(name,meta,Column("id",String,primary_key=True),
                       Column("created",String,index=True),Column("review",String,default="pending"),
                       Column("payload",JSON)) for k,name in {
                         "images":"detection_records","alarms":"alarm_events",
                         "video":"video_tasks","models":"model_versions"}.items()}
        meta.create_all(self.engine)
        for row in self.find("video",limit=None):
            if row["status"] in ("running","queued","stopping"):
                self.put("video",row["id"],dict(row,status="interrupted"))
        for row in self.find("alarms",status="active",limit=None):
            self.put("alarms",row["id"],dict(row,status="interrupted"))

    def put(self,key,uid,value):
        table = self.tables[key]
        q = insert(table).values(id=uid,created=datetime.now().isoformat(timespec="milliseconds"),payload=value)
        with self.engine.begin() as db:
            db.execute(q.on_conflict_do_update(index_elements=["id"],set_={"payload":q.excluded.payload}))

    def review(self,uid,value):
        table = self.tables["alarms"]
        with self.engine.begin() as db:
            db.execute(table.update().where(table.c.id==uid).values(review=value))

    def find(self,key,uid=None,since=None,until=None,label=None,status=None,limit=100,task_id=None):
        t = self.tables[key]
        q = select(t).order_by(t.c.created.desc())
        if uid:
            q = q.where(t.c.id==uid)
        if since:
            q = q.where(t.c.created>=since)
        if until:
            q = q.where(t.c.created<=until)
        if status:
            q = q.where((t.c.review==status)|(t.c.payload["status"].as_string()==status))
        if task_id:
            q = q.where(t.c.payload["task_id"].as_string()==task_id)
        if label:
            if key=="alarms":
                q = q.where(t.c.payload["labels"].as_string().contains('"'+label+'"'))
            else:
                q = q.where((t.c.payload["counts"][label].as_integer()>0)|
                            (t.c.payload["rows"][0]["label"].as_string()==label))
        with self.engine.connect() as db:
            return [dict(r.payload,id=r.id,created=r.created,review=r.review) for r in db.execute(q.limit(limit))]

    def count(self,key,since):
        t = self.tables[key]
        with self.engine.connect() as db:
            return db.scalar(select(func.count()).select_from(t).where(t.c.created>=since))
