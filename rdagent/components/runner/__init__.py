import json

from rdagent.core.developer import Developer
from rdagent.core.experiment import ASpecificExp, Experiment
from rdagent.oai.llm_utils import md5_hash


class CachedRunner(Developer[ASpecificExp]):
    def get_cache_key(self, exp: Experiment) -> str:
        # The same tasks can be evaluated jointly or incrementally against earlier experiments.
        groups = [
            [task.get_task_information() for task in experiment.sub_tasks]
            for experiment in (*exp.based_experiments, exp)
        ]
        return md5_hash(json.dumps(groups))

    def assign_cached_result(self, exp: Experiment, cached_res: Experiment) -> Experiment:
        if exp.based_experiments and exp.based_experiments[-1].result is None:
            exp.based_experiments[-1].result = cached_res.based_experiments[-1].result
        exp.result = cached_res.result
        return exp
