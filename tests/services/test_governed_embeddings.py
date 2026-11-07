import asyncio
import unittest
from unittest.mock import patch
from app.services import governed_embeddings as module


class Client:
    def __init__(self, space_changes=False, duplicate=False):
        self.calls=[];self.space_changes=space_changes;self.duplicate=duplicate
    def __enter__(self):return self
    def __exit__(self,*_):pass
    def post(self,url,headers,json):
        self.calls.append(json)
        space='different' if self.space_changes and len(self.calls)>1 else 'gpu-space'
        rows=[{'index':i,'embedding':[float(text),1.0]} for i,text in enumerate(json['input'])]
        if self.duplicate and len(rows)>1:rows[1]['index']=0
        class R:
            status_code=200
            def json(self):return {'bpbatam_embedding_space':space,'data':rows}
        return R()


class GovernedBatchTests(unittest.TestCase):
    def run_case(self,client,callback):
        embedding=module.GovernedEmbeddings()
        with patch.object(module.httpx,'Client',return_value=client),patch.object(embedding,'credential',return_value={'baseURL':'http://router/v1','key':'synthetic-key','model':'embedding-slot'}):
            return callback(embedding)

    def test_dense_inputs_are_batched_without_loss_and_space_is_pinned(self):
        c=Client();vectors=self.run_case(c,lambda e:e.embed_documents([str(i) for i in range(65)]))
        self.assertEqual([len(x['input']) for x in c.calls],[32,32,1])
        self.assertEqual([v[0] for v in vectors],list(range(65)))
        self.assertEqual(c.calls[1]['bpbatam_embedding_space'],'gpu-space')
        self.assertEqual(c.calls[1]['bpbatam_embedding_dimensions'],2)

    def test_duplicate_indices_and_changed_space_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError,'COUNT_MISMATCH'):
            self.run_case(Client(duplicate=True),lambda e:e.embed_documents(['1','2']))
        with self.assertRaisesRegex(RuntimeError,'SPACE_MISMATCH'):
            self.run_case(Client(space_changes=True),lambda e:e.embed_documents(['1']*33))

    def test_async_query_carries_query_and_space(self):
        vector=self.run_case(Client(),lambda e:asyncio.run(e.aembed_query('42')))
        self.assertEqual(vector.query,'42');self.assertEqual(vector.space,'gpu-space')

    def test_no_principal_cannot_resolve_credentials(self):
        with self.assertRaisesRegex(RuntimeError,'PRINCIPAL_REQUIRED'):
            module.GovernedEmbeddings().credential(None)


if __name__=='__main__':unittest.main()
