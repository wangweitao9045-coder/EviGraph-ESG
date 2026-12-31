import json
from evigraph_esg_core import Index, judge, aggregate, stability, identification, coverage, citation_validity, LABELS

q = ('DEMO',2020,'S09')
r = dict(query=q, matched=True, confidence=.8, vector=[1,0], block='b1',
         type='Quantitative Evidence', text='Staff: 40%', id='p1', location='page 2')
idx = Index([r,dict(r,id='p2',block='b2',confidence=.6,location='page 3'),
             dict(r,id='p3',confidence=.59),dict(r,id='p4',query=('OTHER',2020,'S09'))])
c = dict(id='p1',location='page 2',quote='40%',reference_block='b1')
proposal = dict(indicator='S09',matched=True,confidence=.6,vector=[1,0])
for mode in ('graph','flat'):
    result = idx.retrieve(q,[1,0],mode)
    assert [x['id'] for x in result]==['p1','p2']
    assert idx.trace(q,c,mode) and not idx.trace(q,dict(c,quote='50%'),mode)
    assert not Index([dict(r,text='40% 40%')]).trace(q,c,mode)
    assert idx.paragraph(*q[:2],'b1',[proposal],lambda b,q,ctx: [x['id'] for x in ctx]==['p2'],mode)=={'S09'}
    assert idx.paragraph(*q[:2],'b1',[proposal],lambda *args:False,mode)==set()
decision = judge(q,result,dict(level='Quantitative Disclosure',ids=['p1'],explanation='A percentage is reported.'))
scores = dict.fromkeys(LABELS,0)
scores['S09'] = decision['score']
assert coverage(['a'],['a','b'])==.5 and citation_validity(['valid','invalid','pending'])==(.5,2,1)
assert identification([['S09']],[['S09']])['f1']==1/54
assert len(Index([dict(r,id=str(k)) for k in range(7)]).retrieve(q,[1,0],'graph'))==5
s = stability({'a':{1:['p1'],2:['p1'],3:[]},'b':{1:[],2:[],3:[]}},2)
assert s==dict(stability=1/3,usable=1,empty=1)
assert aggregate(scores)[1]==(1/19)/3
print(json.dumps(dict(decision=decision,scores=aggregate(scores),synthetic_stability=s),indent=2))
