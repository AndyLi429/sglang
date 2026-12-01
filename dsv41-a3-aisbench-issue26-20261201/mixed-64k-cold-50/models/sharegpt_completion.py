from ais_sharegpt import ShareGPTStream
models = [dict(type=ShareGPTStream, attr='service', abbr='dsv41-sharegpt', stream=True, path='/mnt/paas/weights/DeepSeek-V4.1-Flash-1017-w4a8', model='dsv41-a3-int8-indexer', host_ip='127.0.0.1', host_port=25013, request_rate=0, retry=1, max_out_len=1024, batch_size=3, generation_kwargs=dict(temperature=0, ignore_eos=True, return_spec_tokens_details=True))]
