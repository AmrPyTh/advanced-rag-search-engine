import json
import csv
from difflib import SequenceMatcher
from pathlib import Path
import pytest
from evaluation.answer_evaluation_scoring import aggregate,percentile,validate_invocation_budget
from evaluation.run_answer_evaluation import RatePacedProvider,validate_dataset,verify_authorization
from evaluation.run_live_rag_validation import sha256_bytes

def _judgment(qid,category="definition",answerability="answerable",outcome="validated_answer"):
    value={"question_id":qid,"category":category,"expected_answerability":answerability,"final_outcome":outcome,"citation_count":1,"semantically_supported_citations":1,"citations_structurally_valid":True,"end_to_end_latency_ms":100,"input_tokens":100,"output_tokens":10,"thinking_tokens":0,"total_tokens":110}
    if answerability=="answerable":value.update(correctness=1,faithfulness=1,required_elements_total=2,required_elements_present=2)
    else:value.update(abstention_correctness=1,citation_count=0,semantically_supported_citations=0)
    return value

def test_budget_accounting_accepts_exact_ceilings_and_rejects_overage():
    assert validate_invocation_budget(historical_retrieval=26,historical_generation=15,requested_retrieval=10,requested_generation=10,retrieval_ceiling=36,generation_ceiling=25)=={"retrieval_after":36,"generation_after":25}
    with pytest.raises(ValueError,match="retrieval ceiling"):validate_invocation_budget(historical_retrieval=26,historical_generation=15,requested_retrieval=11,requested_generation=10,retrieval_ceiling=36,generation_ceiling=25)

def test_aggregate_separates_answerable_and_abstention_denominators():
    rows=[_judgment(f"A{i}") for i in range(8)]+[_judgment(f"U{i}","unanswerable","unanswerable","validated_abstention") for i in range(2)]
    result=aggregate(rows)
    assert result["answerable_count"]==8 and result["unanswerable_count"]==2
    assert result["answer_correctness"]==1 and result["abstention_correctness"]==1
    assert result["operational_success_rate"]==1

def test_aggregate_completeness_and_false_abstention():
    rows=[_judgment("A1"),_judgment("A2",outcome="validated_abstention"),_judgment("U1","unanswerable","unanswerable","validated_abstention")]
    rows[1]["required_elements_present"]=1
    result=aggregate(rows)
    assert result["answer_completeness"]==0.75 and result["false_abstention_rate"]==0.5

def test_aggregate_rejects_duplicate_ids_and_invalid_citation_counts():
    with pytest.raises(ValueError,match="unique") :aggregate([_judgment("A"),_judgment("A")])
    row=_judgment("A");row["semantically_supported_citations"]=2
    with pytest.raises(ValueError,match="exceeds"):aggregate([row])

def test_percentile_uses_linear_interpolation():
    assert percentile([1,2,3,4],.95)==3.85

def test_dataset_distribution_validation():
    categories=("definition","mechanism","architecture","comparison","unanswerable")
    questions=[]
    for category in categories:
        for _ in range(2):questions.append({"sequence":len(questions)+1,"id":f"Q{len(questions)+1}","category":category})
    validate_dataset({"status":"frozen_before_execution","questions":questions})
    questions[-1]["category"]="definition"
    with pytest.raises(RuntimeError,match="distribution"):validate_dataset({"status":"frozen_before_execution","questions":questions})

def test_authorization_must_match_dataset_and_budget(tmp_path:Path):
    raw=b'{"dataset":"frozen"}';path=tmp_path/"auth.json"
    path.write_text(json.dumps({"status":"owner_approved","dataset_sha256":sha256_bytes(raw),"maximum_quality_retrievals":10,"maximum_generation_requests":10}))
    verify_authorization(raw,path)
    value=json.loads(path.read_text());value["maximum_generation_requests"]=9;path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match="budget mismatch"):verify_authorization(raw,path)

def test_frozen_questions_do_not_duplicate_prior_question_sets():
    root=Path(__file__).resolve().parents[1]
    dataset=json.loads((root/"evaluation/results/answer_evaluation/evaluation_questions.json").read_text())
    development=json.loads((root/"evaluation/development_questions.json").read_text())
    prior=list(development["baseline_questions_preserved"].values())+[x["question"] for x in development["candidates"]]
    with (root/"evaluation/heldout/heldout_questions.csv").open(encoding="utf-8",newline="") as stream:
        prior += [x["question"] for x in csv.DictReader(stream)]
    smoke=json.loads((root/"evaluation/results/mvp_validation/mvp_smoke_test_protocol.json").read_text())
    prior += [x["question"] for x in smoke["scenarios"]]
    for item in dataset["questions"]:
        ratios=[SequenceMatcher(None,item["question"].lower(),old.lower()).ratio() for old in prior]
        assert max(ratios)<0.78, (item["id"],max(ratios))

def test_rate_pacer_enforces_minimum_request_start_interval():
    class Inner:
        provider_id="test";model_id="test";capabilities=None
        def __init__(self):self.calls=0
        def generate(self,request):self.calls+=1;return request
    values=iter([0.0,0.0,2.0,13.0]);sleeps=[];inner=Inner()
    provider=RatePacedProvider(inner,13,clock=lambda:next(values),sleeper=sleeps.append)
    assert provider.generate("one")=="one" and provider.generate("two")=="two"
    assert sleeps==[11.0] and inner.calls==2
