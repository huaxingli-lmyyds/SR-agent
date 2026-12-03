from copy import deepcopy

import pytest

from agent.hpo import HPOService, Objective, OptunaGPStrategy, SearchParameter, SearchSpace, Trial, TrialBudget
from agent.hpo import campaign_adaptation as adaptation
from agent.hpo import campaign_control
from tests.unit.test_hpo_campaign_control import campaign_for
from tests.unit import test_cross_stage as cross_tests

setup_cross_stage = cross_tests.setup_cross_stage
finish = cross_tests.finish


@pytest.fixture
def boundary(setup_cross_stage):
    service, study = setup_cross_stage
    study.scheduler_state['cross_stage_probes_enabled'] = False
    campaign = campaign_for(study)
    campaign.control_state['adaptation_policy'] = adaptation.configure({}, service)
    campaign.control_state['original_search_space']['parameters'][0].update(low=.0001, high=.006)
    for i, trial in enumerate(service.suggest_trials(study, 6)):
        finish(service, study, trial, .1 + .01 * i)
    context = campaign_control.context(service, study, campaign,
        campaign_control.options(service, study, campaign), {})
    response = dict(plan_id='continue', evidence_study_ids=[study.study_id], reason='test a wider region',
        adaptation=dict(sampler_profile='tpe_multivariate', space_changes={'lr': {'low': .0005, 'high': .004}},
            evidence_trial_ids=[context['adaptation']['top_trials'][0]['trial_id']],
            hypothesis='good configurations lie near the upper edge', expected_effect='lower confirmed EER'))
    return service, study, campaign, context, response


def test_resolve_changes_executable_plan_without_mutating_evidence(boundary):
    _, _, _, context, response = boundary
    before = deepcopy(context)
    campaign_control.validate_response(response, context)
    plan = campaign_control.resolve_response(response, context)
    assert context == before
    assert plan['search_space']['parameters'][0]['high'] == .004
    assert plan['sampler_config']['multivariate'] is True
    assert plan['campaign_adaptation']['decision'] == response['adaptation']
    assert plan['estimated_cost']['complete'] is False
    assert plan['budgets'] == context['plans']['continue']['budgets']


@pytest.mark.parametrize('kind', ['outside', 'tiny', 'huge', 'nan', 'unknown', 'fake_evidence', 'extra', 'unknown_sampler'])
def test_reject_invalid_decisions(boundary, kind):
    _, _, _, context, response = boundary
    change = response['adaptation']
    if kind == 'outside':
        change['space_changes']['lr']['low'] = -.001
    elif kind == 'tiny':
        change['space_changes']['lr'] = {'low': .001, 'high': .00101}
    elif kind == 'huge':
        change['space_changes']['lr'] = {'low': .0001, 'high': .006}
    elif kind == 'nan':
        change['space_changes']['lr']['high'] = float('nan')
    elif kind == 'unknown':
        change['space_changes'] = {'invented': {'low': 0, 'high': 1}}
    elif kind == 'fake_evidence':
        change['evidence_trial_ids'] = ['invented']
    elif kind == 'extra':
        change['max_total_training_runs'] = 1000
    else:
        change['sampler_profile'] = 'invented'
    with pytest.raises(ValueError):
        campaign_control.validate_response(response, context)


def test_gp_requires_target_budget_history_and_forces_sequential_batch(boundary):
    _, _, _, context, response = boundary
    response['adaptation'].update(sampler_profile='gp', space_changes={})
    plan = campaign_control.resolve_response(response, context)
    assert plan['sampler'] == 'gp' and plan['candidate_batch_size'] == 1
    context['plans']['continue']['budgets'][0]['epochs'] = 2
    with pytest.raises(ValueError, match='same-budget'):
        campaign_control.resolve_response(response, context)


def test_cooldown_covers_preset_global_reset_and_ignores_diagnostics(boundary):
    service, study, campaign, _, response = boundary
    campaign.study_summaries[-1]['adaptation_outcome'] = {'changed': True}
    context = campaign_control.context(service, study, campaign,
        campaign_control.options(service, study, campaign), {})
    assert not context['adaptation']['eligible']
    assert context['adaptation']['reason'] == 'cooldown'
    assert 'global_explore' not in context['plans']
    with pytest.raises(ValueError, match='unavailable'):
        campaign_control.validate_response(response, context)
    diagnostic = {**deepcopy(campaign.study_summaries[-1]), 'campaign_validation': {'kind': 'pair'}}
    campaign.study_summaries.append(diagnostic)
    assert not adaptation.evidence(service, study, campaign)['eligible']
    normal = deepcopy(campaign.study_summaries[0])
    normal.pop('adaptation_outcome')
    campaign.study_summaries.append(normal)
    assert adaptation.evidence(service, study, campaign)['eligible']


def test_rules_have_same_adaptation_authority(boundary):
    _, _, _, context, _ = boundary
    context['adaptation']['signals']['boundary_pressure'] = [{'parameter': 'lr', 'edge': 'high'}]
    response = campaign_control.rule_response(context)
    campaign_control.validate_response(response, context)
    assert response['adaptation']['space_changes']['lr']['high'] > .003


def test_domain_edits_respect_log_width_and_categories():
    space = {'parameters': [dict(name='lr', parameter_type='float', low=.001, high=.01, scale='log'),
                            dict(name='batch', parameter_type='categorical', choices=[16, 32])], 'constraints': []}
    outer = deepcopy(space)
    outer['parameters'][0].update(low=.0001, high=.1)
    info = {'current_space': space, 'allowed_space': outer, 'policy': adaptation.DEFAULTS}
    edited = adaptation._edit_space(space, {'lr': {'low': .0001, 'high': .01}, 'batch': {'choices': [16]}}, info)
    assert edited['parameters'][1]['choices'] == [16]
    for changes in ({'lr': {'low': 0, 'high': .01}}, {'batch': {'choices': [64]}}, {'batch': {'choices': []}}):
        with pytest.raises(ValueError):
            adaptation._edit_space(space, changes, info)


@pytest.mark.parametrize('value', [{'cooldown_studies': -1}, {'min_observations': True},
    {'max_width_factor': 1}, {'sampler_profiles': ['gp', 'gp']}, {'unknown': 1}])
def test_invalid_policy_rejected(value):
    with pytest.raises(ValueError):
        adaptation.configure(value, HPOService)


def test_real_gp_fits_observed_history_and_proposes_unique_bounded_point(monkeypatch):
    pytest.importorskip('optuna')
    from optuna.samplers._gp import sampler as gp_sampler_module
    # Patch the sampler's lazy-module proxy, which can already hold a copied
    # function after earlier GP integrations run in the same Python process.
    gp_module = gp_sampler_module.gp
    fits = []
    original = gp_module.fit_kernel_params

    def fit(*args, **kwargs):
        fits.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(gp_module, 'fit_kernel_params', fit)
    space = SearchSpace([SearchParameter('lr', 'float', low=.0001, high=.01, scale='log')])
    history = [Trial(f't{i}', {'lr': x}, TrialBudget('full'), status='completed',
                     metrics={'eer': (x - .004) ** 2}) for i, x in enumerate([.0002, .001, .002, .005, .009])]
    suggested = OptunaGPStrategy().suggest(space, 1, seed=17, existing=[t.parameters for t in history],
        history=history, objective=Objective('eer'), config={'n_startup_trials': 5})
    assert fits and len(suggested) == 1
    assert .0001 <= suggested[0]['lr'] <= .01
    assert suggested[0] not in [t.parameters for t in history]
