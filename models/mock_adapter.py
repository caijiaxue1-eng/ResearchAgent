import json
from tools.registry import dump

def completion(message, reason, usage=None):
    return {'choices':[{'index':0,'message':message,'finish_reason':reason}], 'usage':usage}


def call(id, name, args):
    return {'id':id,'type':'function','function':{'name':name,'arguments':dump(args)}}

class MockAdapter:
    """Deterministic demo; deliberately does not interpret arbitrary user tasks."""
    def invoke(self, messages, tools):
        if len(messages)==2:
            c=call('c1','search_papers',{'query':'Agent'})
        else:
            r=json.loads(messages[-1]['content'])
            if not r['ok']:
                return completion({'role':'assistant','content':'工具执行失败。'},'stop')
            if len(messages)==4:
                c=call('c2','count_papers',{'papers':r['result']})
            else:
                return completion({'role':'assistant','content':f"共找到 {r['result']} 篇示例论文。"},'stop')
        return completion({'role':'assistant','content':None,'tool_calls':[c]},'tool_calls')
