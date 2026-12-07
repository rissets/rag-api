import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from app.services import governed_embeddings as module


class Client:
    def __init__(self, space_changes=False, duplicate=False, dimensions=2):
        self.calls=[];self.space_changes=space_changes;self.duplicate=duplicate;self.dimensions=dimensions
    def __enter__(self):return self
    def __exit__(self,*_):pass
    def post(self,url,headers,json):
        self.calls.append(json)
        space='different' if self.space_changes and len(self.calls)>1 else 'gpu-space'
        rows=[{'index':i,'embedding':[float(text),1.0]} for i,text in enumerate(json['input'])]
        if self.duplicate and len(rows)>1:rows[1]['index']=0
        class R:
            status_code=200
            def json(inner):return {'bpbatam_embedding_space':space,'bpbatam_embedding_dimensions':self.dimensions,'data':rows}
        return R()


class GovernedBatchTests(unittest.TestCase):
    def run_case(self,client,callback,model="embedding-slot"):
        embedding=module.GovernedEmbeddings()
        with patch.object(module.httpx,'Client',return_value=client),patch.object(embedding,'credential',return_value={'baseURL':'http://router/v1','key':'synthetic-key','model':model}):
            return callback(embedding)

    def test_dense_inputs_are_batched_without_loss_and_space_is_pinned(self):
        c=Client();vectors=self.run_case(c,lambda e:e.embed_documents([str(i) for i in range(65)]))
        self.assertEqual([len(x['input']) for x in c.calls],[32,32,1])
        self.assertEqual([v[0] for v in vectors],list(range(65)))
        self.assertEqual(c.calls[1]['bpbatam_embedding_space'],'gpu-space')
        self.assertEqual(c.calls[1]['bpbatam_embedding_dimensions'],2)

    def test_cp_managed_embedding_batches_fit_the_dgx_limit(self):
        client = Client()
        vectors = self.run_case(client, lambda e: e.embed_documents([str(i) for i in range(33)]),
                                model="local-embed/media-embed")
        self.assertEqual([len(body["input"]) for body in client.calls], [16, 16, 1])
        self.assertEqual([v[0] for v in vectors], list(range(33)))
        for body in client.calls[1:]:
            self.assertEqual(body["bpbatam_embedding_space"], "gpu-space")
            self.assertEqual(body["bpbatam_embedding_dimensions"], 2)

    def test_gateway_space_refusal_is_reported_as_mismatch(self):
        client = Client()
        client.post = lambda *args, **kwargs: httpx.Response(409, json={
            "error": {"code": "EMBEDDING_SPACE_NOT_CONFIGURED"},
        })
        with self.assertRaisesRegex(RuntimeError, "EMBEDDING_SPACE_MISMATCH"):
            self.run_case(client, lambda e: e.embed_documents(["1"], space="old-space", dimensions=2))

    def test_duplicate_indices_and_changed_space_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError,'COUNT_MISMATCH'):
            self.run_case(Client(duplicate=True),lambda e:e.embed_documents(['1','2']))
        with self.assertRaisesRegex(RuntimeError,'SPACE_MISMATCH'):
            self.run_case(Client(space_changes=True),lambda e:e.embed_documents(['1']*33))
        with self.assertRaisesRegex(RuntimeError, 'INVALID_EMBEDDING_VECTOR'):
            self.run_case(Client(dimensions=3), lambda e:e.embed_documents(['1']))

    def test_async_query_carries_query_and_space(self):
        vector=self.run_case(Client(),lambda e:asyncio.run(e.aembed_query('42')))
        self.assertEqual(vector.query,'42');self.assertEqual(vector.space,'gpu-space')

    def test_rerank_uses_the_resolved_model_and_does_not_dispatch_on_denial(self):
        calls = []

        def handle(request):
            calls.append(request)
            if request.method == "GET":
                assert request.url.params["user_id"] == "subject"
                assert request.url.params["capability"] == "rerank"
                assert request.headers["authorization"] == "Bearer resolver-fixture"
                assert request.headers["x-embedding-delegation"] == "delegation-fixture"
                if request.url.params.get("model") not in (None, "dgx/Qwen/reranker"):
                    return httpx.Response(403)
                return httpx.Response(200, json={
                    "baseURL": "http://router/v1", "key": "subject-fixture", "model": "dgx/Qwen/reranker",
                })
            assert request.url.path == "/v1/rerank"
            assert request.headers["authorization"] == "Bearer subject-fixture"
            assert json.loads(request.content)["model"] == "dgx/Qwen/reranker"
            return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})

        token = module.principal_context.set("subject")
        delegation_token = module.delegation_context.set("delegation-fixture")
        make_client = httpx.Client
        try:
            with (
                patch.dict(module.os.environ, {"BPBATAM_LIBRECHAT_URL": "http://bpchat"}, clear=True),
                patch.object(module, "service_token", return_value="resolver-fixture"),
                patch.object(module.httpx, "Client", side_effect=lambda **kwargs: make_client(
                    transport=httpx.MockTransport(handle), **kwargs
                )),
            ):
                embeddings = module.GovernedEmbeddings()
                self.assertEqual(embeddings.rerank("q", ["doc"])[0]["index"], 0)
                with patch.dict(module.os.environ, {"BPBATAM_RERANK_MODEL": "dgx/Qwen/reranker"}):
                    self.assertEqual(embeddings.rerank("q", ["doc"])[0]["index"], 0)
                with patch.dict(module.os.environ, {"BPBATAM_RERANK_MODEL": "missing/reranker"}):
                    with self.assertRaisesRegex(RuntimeError, "EMBEDDING_ENTITLEMENT_DENIED"):
                        embeddings.rerank("q", ["doc"])
        finally:
            module.delegation_context.reset(delegation_token)
            module.principal_context.reset(token)
        self.assertEqual([request.method for request in calls], ["GET", "POST", "GET", "POST", "GET"])
        self.assertNotIn("model", calls[0].url.params)
        self.assertEqual(calls[2].url.params["model"], "dgx/Qwen/reranker")

    def test_no_principal_cannot_resolve_credentials(self):
        with self.assertRaisesRegex(RuntimeError,'PRINCIPAL_REQUIRED'):
            module.GovernedEmbeddings().credential(None)


if __name__=='__main__':unittest.main()
