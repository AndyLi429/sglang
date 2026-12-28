import json,random
from tokenizers import Tokenizer
from array import array
t=Tokenizer.from_file('/home/weight/DeepSeek-V4.1-Flash-1017/tokenizer.json')
data=json.load(open('/home/w00937173/run_file/ShareGPT_V3_unfiltered_cleaned_split.json'))
random.Random(12345).shuffle(data)
a=array('I')
for row in data:
    a.extend(t.encode('\n'.join(x['value'] for x in row['conversations']),add_special_tokens=False).ids)
    if len(a)>8000000:break
print(len(a))
a.tofile(open('tokens.bin','wb'))
