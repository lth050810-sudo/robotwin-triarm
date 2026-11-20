"""The verified expert sequence, independent of output paths and test runners."""
from envs.utils import ArmTag


def play_stack(task, stop_after='full'):
    if stop_after not in ('setup', 'grasp', 'lift', 'full'):
        raise ValueError('Unknown expert stage')

    def require(ok, label):
        if not ok or not task.plan_success or task.safety_abort:
            raise ValueError('Rejected ' + label)

    stage = task.record_stage
    stage('initial')
    initial = [getattr(task, name).get_pose().p.copy() for name in task.BLOCKS]
    if stop_after == 'setup': return []
    require(task.approach_all(stage), 'approach all')
    require(task.close_all(), 'sync closing')
    stage('all_grasped')
    if stop_after == 'grasp': return []
    for mode in ('prelift', 'secure', 'lift'):
        require(task.sync_lift(mode), 'sync ' + mode)
        stage('sync_' + mode)
    lifts = [float(getattr(task, name).get_pose().p[2] - initial[i][2])
             for i, name in enumerate(task.BLOCKS)]
    task.actual_lifts_m = lifts
    if min(lifts) < .08: raise ValueError('Actual synchronized lift below 80 mm')
    if stop_after == 'lift': return lifts
    require(task.park_waiting_green(), 'park waiting green')
    stage('green_waiting')
    for i in range(3):
        arm = ArmTag('arm_' + str(i))
        actor = getattr(task, 'block_' + str(i))
        if i == 2:
            task.factory_phase = 'top_transfer'
            require(task.prepare_top_transport(), 'top transfer')
            stage('top_transfer')
            task.factory_phase = 'top_staging'
            require(task.stage_top_for_placement(), 'top staging')
            stage('top_staging')
        task.factory_phase = 'place_' + str(i)
        # Third staging already approaches to15mm. Reusing the80mm default
        # would command a65mm upward reversal before the checked setdown.
        pre_dis = .015 if i == 2 else .08
        require(task.move(task.place_actor(actor, arm, target_pose=task.get_sort_target(arm),
                    pre_dis=pre_dis, dis=0., is_open=True, constrain='free',
                    pre_dis_axis=[0., 0., -1.])), 'place ' + str(i))
        row = stage('arm_' + str(i) + '_released')
        if row['states'][i] != 'FREE' or any(row['states'][j] != 'HELD' for j in range(i+1, 3)):
            raise ValueError('Release or waiting grasp state invalid')
        task.factory_phase = 'withdraw_' + str(i)
        require(task.move(task.cube_lift(arm)), 'retreat ' + str(i))
        stage('arm_' + str(i) + '_retreated')
        require(task.move(task.back_to_origin(arm)), 'home ' + str(i))
        stage('arm_' + str(i) + '_home')
        if i == 0: task._triarm_contact.seal_foundation()
        if i == 1: task._triarm_contact.seal_middle()
    # The environment observes automatically. The expert only allows real
    # physics time after withdrawing; it cannot set or latch task success.
    task.factory_phase = 'released_observation'
    for _ in range(125): task._step_scene()
    stage('released_observed')
    if not task.check_success():
        raise ValueError('Measured task success predicate rejected final scene')
    return lifts
