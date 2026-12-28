import os, array
from ais_bench.benchmark.models import VLLMCustomAPI
class ExactTokensAPI(VLLMCustomAPI):
    async def get_request_body(self,input_data,max_out_len,output,**kwargs):
        b=await super().get_request_body(input_data,max_out_len,output,**kwargs)
        if not hasattr(self,'ids'):
            self.ids=array.array('I',open('/tmp/pd1228/tokens.bin','rb').read())
        n=int(os.environ['INPUT_LEN'])
        k=int(os.environ['PREFIX_LEN'])
        i=(int(output.data_id)*11317+int(os.environ['SALT']))%(len(self.ids)-n)
        b['prompt']=(self.ids[:k]+self.ids[i:i+n-k]).tolist()
        b['stream_options']={'include_usage': True}
        if 'PREFILL_RANK' in os.environ:
            b['prefill_rank']=int(os.environ['PREFILL_RANK'])
        return b
