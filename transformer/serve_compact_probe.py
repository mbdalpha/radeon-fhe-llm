"""Serve the compiled level-50 HEAT ingress experiment over a Unix socket."""

import json
from pathlib import Path

from perseus import _pc
import serve_greedy


def compact_entry(graph_dir, input_metas):
    block_inputs = input_metas['block_0']
    embedding, = [name for name, metadata in block_inputs.items() if tuple(metadata) == (22, 1)]
    graph_path = Path(graph_dir) / 'block_0/graph.json'
    graph = json.loads(graph_path.read_text())
    if embedding not in graph['nodes'][0]['inputs']:
        raise ValueError('the archived HEAT embedding is not the first graph input')
    output = 'compact_he_embedding'
    for node in graph['nodes']:
        node['inputs'] = [output if name == embedding else name for name in node['inputs']]
    graph['nodes'].insert(0, {'op_type': 'clone', 'inputs': [embedding], 'input_levels': [50], 'output': output,
                              'output_level': 50, 'output_noise_level': 1, 'step': 'compact_input'})
    graph_path.write_text(json.dumps(graph))
    block_inputs[embedding] = (50, 1)


class CompactHandler(serve_greedy.GreedyHandler):
    def manifest(self, hello):
        compile_programs = _pc.Program.compile

        def compile_with_ingress(graph_dir, plan_dir, **kwargs):
            compact_entry(graph_dir, kwargs['input_metas'])
            return compile_programs(graph_dir, plan_dir, **kwargs)

        _pc.Program.compile = staticmethod(compile_with_ingress)
        try:
            response = super().manifest(hello)
        finally:
            _pc.Program.compile = staticmethod(compile_programs)
        if response['input'] != {'level': 50, 'deg': 1}:
            raise RuntimeError('compact HEAT program did not compile a level-50 input')
        return response


if __name__ == '__main__':
    serve_greedy.GreedyHandler = CompactHandler
    serve_greedy.main()
