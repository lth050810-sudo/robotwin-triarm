# Three-arm wooden block sorting

This follows RoboTwin's task-generation workflow: an authored environment and
task_info, followed by a generated play_once subclass. Generation via
`--response-file` performs static checks only. Physical validation is a separate
explicit test step; generation does not automatically run simulation.

Environment: `envs/sort_woodenblocks_triarm.py`. Three fixed starts, three colored
2 mm pads (red/blue/green), arms 0/1/2 assigned to blocks 0/1/2. The example runs
the arms sequentially and guards every move. The response here is input text;
checked expert output remains in an independent audit directory, not envs_gen.

## Task-local grasp selection

Use contact 0 for arm_0/arm_1 and contact 1 for arm_2, with pre_grasp_dis=0.08.
The environment screens approach, grasp and a same-target-orientation 10 cm lift
using chained joint states. It preserves the original floating state dtype and
other-arm/gripper joints. Physical execution replans from measured state.

Aloha candidate geometry is unchanged, with previously tested tilt index 2 tried
first. Piper candidates tilt toward its own base's horizontal direction rather
than the fixed world -Y side; this task applies a 20 mm reference standoff along
negative grasp X and tries the tested tilt index 9 first. Contact IDs supplied by
the caller are respected. All candidates still undergo the original planning
checks; no feasible sequence raises a clear failure rather than forcing a move.

The asset, public gripper_bias, shared planner/runtime and planner configurations
are unchanged. These settings are specific to this task and layout.

## Placement and success

get_sort_target supplies an actor-origin position and world-aligned target frame
(identity quaternion), not the block quaternion. Use functional_point_id=None,
constrain="free", pre_dis=0.08, dis=0.0, is_open=True,
pre_dis_axis=[0.0, 0.0, -1.0]. The public API aligns actor local +Y with target +Z;
free still performs that alignment. The target-local negative Z vector produces
an approach 8 cm above the goal because the API subtracts it.

Success retains full AABB corners with a 5 mm zone margin, upright >0.98,
pad-height error <=3 mm, open grippers, no gripper contact, corner speed <=10 mm/s,
and 0.4 s of advancing simulation time. It is a final-arrangement criterion;
the independent validation runner additionally checks each arm physically lifts
its assigned block. Repeated success queries do not advance time.

## Validation scope

On 2026-10-26 the staged seed 0 run and final working-copy seeds 0, 1 and 2
completed all 15 guarded moves and the actual task success predicate. Each final
run held success for 3.520 seconds. Code-generation regression passed 101 tests;
task-local grasp selection passed 7 tests, including failed-preference fallback
and explicit third-arm planner/contact routing. Final response-file generation
passed static checks and produced identical bytes to the simulated expert.
Evidence is recorded under
`/root/robotwin-triarm/woodenblock-task-fix-20261026-XLkXT6`.
The independent runner commands a 100 mm lift, requires measured object rise
of at least 80 mm, and checks terminal end-effector errors <=5 mm / 0.05 rad.
Terminal orientation checks do not prove constant orientation throughout motion.
The starts and domain-randomization settings are fixed: different environment
seeds are repeatability checks, not randomized-position coverage.

Asset: existing triarm_woodenblock_annotated/base3, unchanged. Its provisional
50 mm annotations and earlier blocked general geometry review are not superseded
by task-specific simulation success. No general asset/grasp certification is made.
The current planning world models the table; this validation does not establish
complete cross-arm or attached-object collision coverage.

Original asset, public execution/planning code, XPolicyLab, historical data, and
the three planner configurations remain outside this change. No deployment.
