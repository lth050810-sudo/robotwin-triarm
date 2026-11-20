"""Episode-local hold availability from public actions and their execution feedback."""
class HoldCycle:
    def __init__(self):
        self.reset()

    def reset(self):
        self.moved = 0
        self.secured = 0
        self.held = 0
        self.last = None

    def record(self, request):
        mask = sum(1 << i for i, member in enumerate(request['members']) if member)
        self.last = (request['kind'], mask, self.held)

    def observe(self, obs):
        feedback = obs.get('previous_result') or {}
        steps = feedback.get('executed_steps', 0)
        refused = 0
        if self.last is not None:
            kind, members, previous_held = self.last
            if feedback.get('accepted') is True and steps > 0:
                if kind == 2:  # A new accepted close starts a cycle for these arms only.
                    self.moved &= ~members
                    self.secured &= ~members
                elif kind in (0, 1):
                    self.moved |= members & previous_held
                elif kind in (4, 5):
                    self.secured |= members
            elif kind == 4 and feedback.get('accepted') is False and steps == 0:
                refused = members & 7 if members & previous_held else 0
        self.last = None
        states = obs['contact']['states']
        self.held = sum(1 << i for i in range(3) if states.get(f'arm_{i}') == 'HELD')
        return dict(blocked=(self.held & ~self.moved) | self.secured, refused=refused)

