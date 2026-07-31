import socket
import pickle
import time
import math
import random
import sys
import json

# Headless/Autonomous AI Client for Among Us Game
# Connects to server.py and behaves like a human player

# Hallway waypoint network for Skeld map
WAYPOINTS = {
    "Cafe_Center": (3284, 669),
    "Cafe_Left": (2200, 660),
    "Cafe_Right": (4000, 600),
    "Cafe_Bottom": (3500, 1300),
    "Admin": (3817, 1806),
    "Weapons": (4513, 450),
    "O2": (4500, 1000),
    "Navigation": (5610, 1290),
    "Shields": (4700, 1900),
    "Communications": (4500, 2400),
    "Storage": (3100, 2180),
    "Electrical": (2425, 1950),
    "Lower_Engine": (1360, 2180),
    "Upper_Engine": (1360, 699),
    "Reactor": (880, 1474),
    "Security": (1806, 1279),
    "Medbay": (2338, 1147),
    
    # Intersections
    "Weapons_Nav_Corridor": (5200, 600),
    "Nav_Shields_Corridor": (5200, 1800),
    "Shields_Storage_Corridor": (3800, 2200),
    "Lower_Engine_Storage_Corridor": (2200, 2300),
    "Lower_Reactor_Corridor": (900, 2100),
    "Upper_Reactor_Corridor": (900, 700),
    "Security_Lower_Engine": (1500, 1800),
    "Security_Upper_Engine": (1500, 1000),
}

EDGES = {
    "Cafe_Center": ["Cafe_Left", "Cafe_Right", "Cafe_Bottom", "Medbay"],
    "Cafe_Left": ["Cafe_Center", "Upper_Engine", "Medbay"],
    "Cafe_Right": ["Cafe_Center", "Weapons"],
    "Cafe_Bottom": ["Cafe_Center", "Admin", "Storage"],
    "Admin": ["Cafe_Bottom"],
    "Weapons": ["Cafe_Right", "Weapons_Nav_Corridor", "O2"],
    "O2": ["Weapons", "Weapons_Nav_Corridor"],
    "Weapons_Nav_Corridor": ["Weapons", "O2", "Navigation"],
    "Navigation": ["Weapons_Nav_Corridor", "Nav_Shields_Corridor"],
    "Nav_Shields_Corridor": ["Navigation", "Shields"],
    "Shields": ["Nav_Shields_Corridor", "Shields_Storage_Corridor"],
    "Shields_Storage_Corridor": ["Shields", "Storage"],
    "Storage": ["Cafe_Bottom", "Shields_Storage_Corridor", "Communications", "Lower_Engine_Storage_Corridor", "Electrical"],
    "Communications": ["Storage"],
    "Electrical": ["Storage"],
    "Lower_Engine_Storage_Corridor": ["Storage", "Lower_Engine", "Security_Lower_Engine"],
    "Lower_Engine": ["Lower_Engine_Storage_Corridor", "Lower_Reactor_Corridor", "Security_Lower_Engine"],
    "Lower_Reactor_Corridor": ["Lower_Engine", "Reactor"],
    "Reactor": ["Lower_Reactor_Corridor", "Upper_Reactor_Corridor", "Security"],
    "Upper_Reactor_Corridor": ["Reactor", "Upper_Engine"],
    "Upper_Engine": ["Upper_Reactor_Corridor", "Cafe_Left", "Security_Upper_Engine"],
    "Security_Upper_Engine": ["Upper_Engine", "Security"],
    "Security_Lower_Engine": ["Lower_Engine_Storage_Corridor", "Lower_Engine", "Security"],
    "Security": ["Reactor", "Security_Upper_Engine", "Security_Lower_Engine", "Medbay"],
    "Medbay": ["Cafe_Center", "Cafe_Left", "Security"]
}

TASKS = {
    "Weapons (Asteroids)": (4513, 450),
    "Lower Engine Output": (1127, 2318),
    "Upper Engine Align": (1117, 837),
    "Navigation (Stabilize)": (5610, 1290),
    "Electrical (Generator)": (2472, 1721),
    "Admin Swipe": (3817, 1806),
    "Cafeteria (Garbage)": (3940, 321),
    "Cafeteria (Wifi)": (3700, 1554),
    "Storage (Wires)": (3166, 1846),
    "Reactor (Divert Power)": (1031, 1216),
    "Storage (Gas Can)": (3056, 2443),
    "Lower Engine Fuel": (1226, 2300)
}

class SimpleNN:
    def __init__(self, filepath="suspicion_model.json"):
        try:
            with open(filepath, "r") as f:
                model_data = json.load(f)
            self.w1 = model_data["w1"]
            self.b1 = model_data["b1"]
            self.w2 = model_data["w2"]
            self.b2 = model_data["b2"]
            self.loaded = True
        except Exception:
            self.loaded = False

    def forward(self, x):
        if not self.loaded:
            # Fallback heuristic
            score = (min(5.0, x[0]) / 5.0) * 0.2 + min(1.0, x[1]) * 0.3 + min(1.0, x[2]) * 0.3 + x[3] * 0.2
            return min(1.0, max(0.0, score))
        
        # Hidden Layer
        h_outputs = []
        for j in range(8):
            val = self.b1[j]
            for i in range(4):
                val += x[i] * self.w1[i][j]
            h_outputs.append(max(0.0, val))
        
        # Output Layer
        o_input = self.b2[0]
        for j in range(8):
            o_input += h_outputs[j] * self.w2[j][0]
        
        o_input = max(-20.0, min(20.0, o_input))
        return 1.0 / (1.0 + math.exp(-o_input))

class AIAgent:
    def __init__(self, server_ip="127.0.0.1"):
        self.server_ip = server_ip
        self.port = 4321
        self.player_id = 0
        self.color = "Green"
        self.tasks_completed = 0
        
        # Position variables
        self.x = 3284
        self.y = 669
        self.alive = True
        self.imposter = False
        
        # Pathfinding & task states
        self.target_task = None
        self.path = []
        self.state = "WALKING" # WALKING, DOING_TASK, MEETING
        self.task_timer = 0
        
        # Meeting variables
        self.in_meeting = False
        self.voted = None
        self.latest_chat_msg = ""
        self.latest_chat_id = 0
        self.chat_messages_history = []
        self.chat_player_msg_ids = {}
        self.chat_ticks = 0
        
        # Behavioral tracking databases
        self.tracker_player_rooms = {}
        self.tracker_room_history = {}
        self.tracker_task_timers = {}
        self.tracker_task_completions = {}
        self.tracker_faked_tasks = {}
        self.tracker_lies = {}
        self.tracker_task_deviations = {}
        self.tracker_corpse_proximity = {}
        self.tracker_alive_status = {}
        self.tracker_pos_corpse = {}
        self.tracker_colours = {}
        
        # Load Suspicion neural model
        self.model = SimpleNN()
        
        # Socket setup
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    def connect(self):
        print(f"Connecting to server at {self.server_ip}...")
        self.sock.connect((self.server_ip, self.port))
        
        # Receive ID update
        data = self.sock.recv(8192)
        event = pickle.loads(data)
        if event[0] == 'id update':
            self.player_id = event[1]
            print(f"Assigned Player ID: {self.player_id}")
            
    def get_room_from_pos(self, px, py):
        rooms = {
            "Cafeteria": ((3277, 658), 750),
            "Medbay": ((2338, 1147), 450),
            "Security": ((1806, 1279), 350),
            "Reactor": ((880, 1474), 450),
            "Upper Engine": ((1360, 699), 400),
            "Lower Engine": ((1360, 2180), 400),
            "Electrical": ((2425, 1950), 570),
            "Storage": ((3100, 2180), 580),
            "Admin": ((3817, 1806), 400),
            "Communications": ((4500, 2400), 370),
            "O2": ((4500, 1000), 250),
            "Navigation": ((5610, 1290), 300),
            "Weapons": ((4513, 450), 400),
            "Shields": ((4700, 1900), 400)
        }
        for name, (center, radius) in rooms.items():
            dist = math.hypot(px - center[0], py - center[1])
            if dist <= radius:
                return name
        return "Hallway"

    def find_shortest_waypoint_path(self, start_pos, target_pos):
        # 1. Find nearest waypoints
        start_wp = min(WAYPOINTS.keys(), key=lambda w: math.hypot(start_pos[0] - WAYPOINTS[w][0], start_pos[1] - WAYPOINTS[w][1]))
        target_wp = min(WAYPOINTS.keys(), key=lambda w: math.hypot(target_pos[0] - WAYPOINTS[w][0], target_pos[1] - WAYPOINTS[w][1]))
        
        # 2. Dijkstra
        queue = [(0, start_wp, [])]
        visited = set()
        while queue:
            queue.sort()
            cost, current, path = queue.pop(0)
            if current == target_wp:
                return [WAYPOINTS[node] for node in (path + [current])]
            if current in visited:
                continue
            visited.add(current)
            for neighbor in EDGES.get(current, []):
                if neighbor not in visited:
                    n_pos = WAYPOINTS[neighbor]
                    c_pos = WAYPOINTS[current]
                    dist = math.hypot(n_pos[0] - c_pos[0], n_pos[1] - c_pos[1])
                    queue.append((cost + dist, neighbor, path + [current]))
        return [target_pos]

    def update_player_tracker(self, players):
        now_ms = int(time.time() * 1000)
        for p in players:
            pid = p[0]
            if pid == self.player_id:
                continue # Skip tracking self
                
            px, py = p[1], p[2]
            palive = p[3]
            pcolour = p[10]
            ptasks = p[11]
            pimposter = p[15]
            
            # Unpack Corpse/Ghost details
            pgot_reported = p[22]
            
            self.tracker_alive_status[pid] = palive
            self.tracker_colours[pid] = pcolour
            
            if not palive:
                # Corpse pos is mapped to current coords if dead but not ghost
                self.tracker_pos_corpse[pid] = (px, py)

            # Initialize tracking structures
            if pid not in self.tracker_player_rooms:
                self.tracker_player_rooms[pid] = "Hallway"
                self.tracker_room_history[pid] = []
                self.tracker_task_timers[pid] = {}
                self.tracker_task_completions[pid] = ptasks
                self.tracker_faked_tasks[pid] = 0
                self.tracker_lies[pid] = 0
                self.tracker_task_deviations[pid] = []
                self.tracker_corpse_proximity[pid] = 0.0

            # Room tracker
            room = self.get_room_from_pos(px, py)
            old_room = self.tracker_player_rooms[pid]
            if room != old_room:
                self.tracker_player_rooms[pid] = room
                self.tracker_room_history[pid].append((room, now_ms))
                if len(self.tracker_room_history[pid]) > 50:
                    self.tracker_room_history[pid].pop(0)

            # Task tracking
            current_task_zone = None
            for tname, tpos in TASKS.items():
                if math.hypot(px - tpos[0], py - tpos[1]) <= 200:
                    current_task_zone = tname
                    break

            if current_task_zone:
                if current_task_zone not in self.tracker_task_timers[pid]:
                    self.tracker_task_timers[pid][current_task_zone] = now_ms
            else:
                for tname, start_time in list(self.tracker_task_timers[pid].items()):
                    elapsed = (now_ms - start_time) / 1000.0
                    if elapsed > 1.0:
                        dev = abs(elapsed - 6.5)
                        self.tracker_task_deviations[pid].append(dev)
                        if len(self.tracker_task_deviations[pid]) > 10:
                            self.tracker_task_deviations[pid].pop(0)
                    del self.tracker_task_timers[pid][tname]

            # Faked Tasks checker
            if ptasks > self.tracker_task_completions[pid]:
                diff = ptasks - self.tracker_task_completions[pid]
                self.tracker_task_completions[pid] = ptasks
                
                was_near_task = False
                if current_task_zone:
                    was_near_task = True
                else:
                    for tname, start_time in self.tracker_task_timers[pid].items():
                        if (now_ms - start_time) < 4000:
                            was_near_task = True
                            break
                            
                if not was_near_task:
                    self.tracker_faked_tasks[pid] += diff

            # Dead body proximity check
            for dead_id, dead_alive in self.tracker_alive_status.items():
                if not dead_alive and dead_id in self.tracker_pos_corpse:
                    corpse_pos = self.tracker_pos_corpse[dead_id]
                    dist = math.hypot(px - corpse_pos[0], py - corpse_pos[1])
                    if dist < 250:
                        prox = 1.0 - (dist / 250.0)
                        self.tracker_corpse_proximity[pid] = max(self.tracker_corpse_proximity[pid], prox)

            # Replicate Chat Claim Parser
            platest_chat = p[25]
            platest_chat_id = p[26]
            if platest_chat_id > self.chat_player_msg_ids.get(pid, 0):
                self.chat_player_msg_ids[pid] = platest_chat_id
                if platest_chat:
                    self.parse_chat_claim(pcolour, platest_chat)

    def parse_chat_claim(self, sender_color, message):
        msg_lower = message.lower()
        sender_pid = None
        for pid, color in self.tracker_colours.items():
            if color == sender_color:
                sender_pid = pid
                break
                
        if sender_pid is None:
            return

        claimed_room = None
        for r in WAYPOINTS.keys():
            if f"was in {r.lower()}" in msg_lower or f"i was in {r.lower()}" in msg_lower or f"in {r.lower()}" in msg_lower:
                claimed_room = r
                break

        if claimed_room:
            now_ms = int(time.time() * 1000)
            was_there = False
            for room, entry_time in self.tracker_room_history.get(sender_pid, []):
                if room.lower() == claimed_room.lower() and (now_ms - entry_time) < 25000:
                    was_there = True
                    break
            if self.tracker_player_rooms.get(sender_pid, "").lower() == claimed_room.lower():
                was_there = True
                
            if not was_there:
                self.tracker_lies[sender_pid] += 1

    def calculate_suspicion(self, pid):
        # features: [task_deviation, faked_tasks, lies, corpse_proximity]
        devs = self.tracker_task_deviations.get(pid, [])
        task_deviation = sum(devs) / len(devs) if devs else 0.0
        faked_tasks = float(self.tracker_faked_tasks.get(pid, 0))
        lies = float(self.tracker_lies.get(pid, 0))
        corpse_proximity = self.tracker_corpse_proximity.get(pid, 0.0)
        
        return self.model.forward([task_deviation, faked_tasks, lies, corpse_proximity])

    def choose_accusation(self):
        # Pick the player with the highest suspicion score > 0.65
        highest_sus = 0.0
        target_pid = None
        
        for pid in self.tracker_colours.keys():
            prob = self.calculate_suspicion(pid)
            if prob > highest_sus:
                highest_sus = prob
                target_pid = pid
                
        if highest_sus > 0.65 and target_pid is not None:
            color = self.tracker_colours[target_pid]
            # Accusation dynamic phrases
            fakes = self.tracker_faked_tasks.get(target_pid, 0)
            lies = self.tracker_lies.get(target_pid, 0)
            prox = self.tracker_corpse_proximity.get(target_pid, 0.0)
            
            if lies > 0:
                return f"{color} is lying! Their claims about room locations don't match tracking logs."
            elif fakes > 0:
                return f"{color} finished tasks immediately when they weren't in task zones! Sus faking."
            elif prox > 0.7:
                return f"I saw {color} close to the dead body location."
            else:
                return f"{color} is suspicious. Sus level calculated is {int(highest_sus*100)}%."
        
        return random.choice(["I was in Cafeteria.", "I'm doing my tasks.", "Who died? Where was the body?"])

    def run(self):
        self.connect()
        
        # Task coordinate values list
        task_names = list(TASKS.keys())
        self.target_task = random.choice(task_names)
        task_pos = TASKS[self.target_task]
        self.path = self.find_shortest_waypoint_path((self.x, self.y), task_pos)
        
        last_tick = time.time()
        
        while True:
            # 30 Hz tick loop
            now = time.time()
            dt = now - last_tick
            if dt < 0.033:
                time.sleep(0.033 - dt)
                continue
            last_tick = now
            
            # Read network state from server
            try:
                self.sock.settimeout(0.01)
                data = self.sock.recv(8192)
                if data:
                    event = pickle.loads(data)
                    if event[0] == 'player locations':
                        event.pop(0) # Remove key
                        
                        # Process updates
                        self.update_player_tracker(event)
                        
                        # Check meeting active state of other players
                        meeting_active = False
                        for p in event:
                            if p[17] == 1 or p[16] == 1: # emergency_sync / emerg_meeting
                                meeting_active = True
                                break
                        
                        if meeting_active and not self.in_meeting:
                            print("Meeting called!")
                            self.in_meeting = True
                            self.state = "MEETING"
                            self.chat_ticks = 0
                            self.voted = None
                        elif not meeting_active and self.in_meeting:
                            print("Meeting ended!")
                            self.in_meeting = False
                            self.state = "WALKING"
                            self.target_task = random.choice(task_names)
                            self.path = self.find_shortest_waypoint_path((self.x, self.y), TASKS[self.target_task])
            except socket.timeout:
                pass
            except Exception as e:
                print("Socket read exception:", e)
                break

            # Handle states
            if self.state == "WALKING":
                if self.path:
                    target = self.path[0]
                    dx = target[0] - self.x
                    dy = target[1] - self.y
                    dist = math.hypot(dx, dy)
                    
                    # Move speed (roughly 120 pixels/sec)
                    step = 120.0 * 0.033
                    if dist <= step:
                        self.x, self.y = target
                        self.path.pop(0)
                    else:
                        self.x += (dx / dist) * step
                        self.y += (dy / dist) * step
                else:
                    # Reached target task coordinate
                    print(f"Reached task: {self.target_task}. Performing task...")
                    self.state = "DOING_TASK"
                    self.task_timer = int(time.time() * 1000)
                    
            elif self.state == "DOING_TASK":
                # Stand still for 6 seconds
                if int(time.time() * 1000) - self.task_timer > 6000:
                    self.tasks_completed += 1
                    print(f"Task completed! Total: {self.tasks_completed}")
                    self.state = "WALKING"
                    # Select next random task
                    self.target_task = random.choice(task_names)
                    self.path = self.find_shortest_waypoint_path((self.x, self.y), TASKS[self.target_task])
                    
            elif self.state == "MEETING":
                # AI Chat Discussion Tick Sequence
                self.chat_ticks += 1
                if self.chat_ticks == 60: # After ~2 seconds
                    # Choose dynamic statement
                    accusation = self.choose_accusation()
                    print(f"AI Accuses: {accusation}")
                    self.latest_chat_msg = accusation
                    self.latest_chat_id = int(time.time() * 1000)
                elif self.chat_ticks == 150: # After ~5 seconds (voting phase)
                    # Vote for highest suspicion player
                    highest_sus = 0.0
                    target_color = None
                    for pid in self.tracker_colours.keys():
                        prob = self.calculate_suspicion(pid)
                        if prob > highest_sus:
                            highest_sus = prob
                            target_color = self.tracker_colours[pid]
                            
                    if highest_sus > 0.60:
                        self.voted = target_color
                        print(f"AI Votes for: {self.voted}")
                    else:
                        self.voted = "Skip"
                        print("AI Votes to Skip")

            # Pack local client state update to send to server
            # ge array index schema matching game.py
            ge = ['position update', self.player_id, self.x, self.y, self.alive,
                  "self.player.player_imgs_down", "[0]", 0, 0, 0, 0,
                  self.color, self.tasks_completed, 0, 0, 0, self.imposter,
                  1 if self.in_meeting else 0, self.voted, 0, None, None,
                  0, False, 0, None, self.latest_chat_msg, self.latest_chat_id]

            try:
                self.sock.send(pickle.dumps(ge))
                # Reset chat values once sent so we don't spam
                self.latest_chat_msg = ""
            except Exception as e:
                print("Socket send exception:", e)
                break

if __name__ == "__main__":
    ip = "127.0.0.1"
    if len(sys.argv) > 1:
        ip = sys.argv[1]
    
    agent = AIAgent(ip)
    try:
        agent.run()
    except KeyboardInterrupt:
        print("\nAI Agent shutting down.")
