"""Grounded short-answer and multi-turn experiment tasks with reference actions."""
import hashlib
import json
import random
from statistics import median

def key(value):
    return hashlib.sha256(("dgpp-training-v1/"+str(value)).encode()).hexdigest()

def deterministic(number):
    return random.Random(int(key(number)[:16],16))

def short_case(i):
    g=deterministic(f"short/{i}")
    a,b=g.sample(range(12,197),2)
    names=g.sample("ash birch cedar elm fir hazel juniper maple oak pine willow yew".split(),5)
    data=[(name,g.randrange(1,50)) for name in names]
    pairs=", ".join(f"{n}={v}" for n,v in data)
    kind=i%8
    if kind==0:
        prompt=f"A run processed {a*b} items in {b} seconds. Return the integer throughput only."
        why=f"{a*b} divided by {b} is {a}."; answer=str(a)
    elif kind==1:
        prompt=f"Sort the entries by decreasing count, breaking ties alphabetically. Give just the first two names separated by a comma and a space. {pairs}"
        order=sorted(data,key=lambda p:(-p[1],p[0]))[:2]
        why="The two highest entries in order are "+", ".join(f"{n} ({v})" for n,v in order)+"."
        answer=", ".join(n for n,_ in order)
    elif kind==2:
        prompt=f"My cache allowance is {a} MiB. {b} MiB is already occupied. How many additional MiB fit? Give zero if it is already over budget. Answer in one sentence."
        room=max(0,a-b);why=f"The remaining allowance is {a} minus {b}, floored at zero."
        answer=f"{room} additional MiB fit."
    elif kind==3:
        prompt=f"Here are five latency readings in microseconds: {', '.join(str(v) for n,v in data)}. Return their median as JSON with the sole key median_us."
        result=int(median(v for n,v in data));why=f"The middle of the five sorted readings is {result}."
        answer=json.dumps({"median_us":result})
    elif kind==4:
        prompt=f"The draft report says {a} of {a+b} tasks passed. The correction says {b} more passed. Give the corrected fraction without simplifying it."
        why=f"The denominator stays {a+b}. The corrected numerator is {a}+{b}."
        answer=f"{a+b}/{a+b}"
    elif kind==5:
        prompt=f"The queue contains {', '.join(names)} in this order. Remove {names[1]} and {names[3]}. Output a JSON array preserving the order."
        why=f"The first, third, and fifth entries remain."
        answer=json.dumps([names[0],names[2],names[4]])
    elif kind==6:
        prompt=f"A report gives the elapsed time ({a} seconds), but omits the number of tokens. Can we compute tokens per second? State the missing measurement in one sentence."
        why="Elapsed time supplies only the denominator."
        answer="We need the number of tokens processed to calculate tokens per second."
    else:
        threshold=g.choice([10,20,30]);selected=sorted(n for n,v in data if v>=threshold)
        prompt=f"List the names with values at least {threshold} in alphabetical order as a JSON array. Measurements: {pairs}."
        why=f"Filter using an inclusive threshold of {threshold}, then sort the retained names."
        answer=json.dumps(selected)
    return dict(id=f"short/{i}",family="short",group=f"short/{i}",effort=50,
                messages=[dict(role="user",content=prompt),dict(role="assistant",reasoning_content=why,content=answer)])

def function(name,description,arg):
    return {"type":"function","function":{"name":name,"description":description,"parameters":{
        "type":"object","properties":{arg:{"type":"string"}},"required":[arg],"additionalProperties":False}}}

def tool_case(i):
    g=deterministic(f"tools/{i}")
    label=g.choice(["benchmark","render","calibration","integration","simulation","validation"])
    group=f"{label}-{key(i)[:7]}"
    ids=[group+"-"+k for k in ("a","b","c")]
    reports={n:dict(run=n,passed=g.randrange(3,41),wall_seconds=g.randrange(35,290),eligible=True) for n in ids}
    if i%4==0:reports[ids[1]]["eligible"]=False
    what=i%4
    field=["passed","wall_seconds","passed","wall_seconds"][what]
    include_summary=(i//4)%3
    directory=[{k:r[k] for k in (("run","eligible",field) if include_summary==2 or (include_summary==1 and j!=2) else ("run","eligible"))} for j,r in enumerate(reports.values())]
    tools=[function("list_runs","List runs in a group, including available summary measurements.","group"),
           function("read_report","Read the measurements for a single run.","run")]
    question=[f"Which eligible run in {group} passed the most tests? Break ties by run ID. Give the ID only.",
              f"For group {group}, what was the total elapsed time across eligible runs? Answer in seconds.",
              f"Compare the pass count of {ids[0]} with {ids[2]}. Give the signed difference, first minus second.",
              f"Which eligible run in {group} finished fastest? Break ties by run ID. Give its ID and seconds."][what]
    messages=[dict(role="user",content=question)]
    n_calls=0
    def call(name,args,result,why):
        nonlocal n_calls
        n_calls+=1
        cid=f"call_{n_calls}"
        messages.extend([dict(role="assistant",content="",reasoning_content=why,tool_calls=[
            {"id":cid,"type":"function","function":{"name":name,"arguments":json.dumps(args)}}]),
            dict(role="tool",tool_call_id=cid,content=json.dumps(result))])
    if what==2:
        selected=[ids[0],ids[2]]
        for n in selected:
            call("read_report",{"run":n},reports[n],f"I need the measured count for {n}.")
    else:
        call("list_runs",{"group":group},directory,"I need the eligible runs and the measurements the index already contains.")
        selected=[r["run"] for r in directory if r["eligible"]]
        for row in directory:
            if row["eligible"] and field not in row:
                n=row["run"];call("read_report",{"run":n},reports[n],f"The index omits {field} for {n}.")
    values={n:reports[n][field] for n in selected}
    if what==0:
        answer=min(values,key=lambda n:(-values[n],n)); why=f"{answer} leads with {values[answer]} passed tests."
    elif what==1:
        answer=f"{sum(values.values())} seconds";why="The eligible measurements are "+" + ".join(map(str,values.values()))+" seconds."
    elif what==2:
        delta=values[ids[0]]-values[ids[2]];answer=f"{delta:+d}";why=f"The requested difference is {values[ids[0]]} minus {values[ids[2]]}."
    else:
        winner=min(values,key=lambda n:(values[n],n));answer=f"{winner}, {values[winner]} seconds";why=f"The minimum eligible elapsed time is {values[winner]} seconds."
    messages.append(dict(role="assistant",reasoning_content=why,content=answer))
    return dict(id=f"tools/{i}",group=group,family="tools",effort=50,messages=messages,tools=tools)
