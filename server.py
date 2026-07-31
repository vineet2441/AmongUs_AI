import socket
import select
import random
import pickle
import time

BUFFERSIZE = 8192
PORT = 4321

print("Server Address: " + socket.gethostbyname(socket.gethostname()))

class Minion:
  def __init__(self, player_id):
    self.player_id = player_id
    self.x = 50
    self.y = 50
    self.sync_img = None
    self.sync_img_index = None
    self.left_img_index = 0
    self.right_img_index = 0
    self.up_img_index = 0
    self.down_img_index = 0
    self.alive_status = True
    self.player_colour = None
    self.tasks_completed = 0
    self.sabotagelights_sync = 0
    self.sabotagereactor_sync = 0
    self.victim_id = 0
    self.imposter = False
    self.emergency_sync = 0
    self.voted = None
    self.got_votes = 0
    self.emergency_meeting_img_sync = None
    self.emergency_meeting_img_sync_report = None
    self.victim_id_report = 0
    self.got_reported = False
    self.eject_sync = False
    self.eject_img = None
    self.latest_chat_msg = ""
    self.latest_chat_id = 0

minionmap = {}
outgoing = []
client_to_id = {} # Map socket connection to player_id

def updateWorld(message):
  try:
    arr = pickle.loads(message)
  except Exception:
    return
    
  player_id = arr[1]
  x = arr[2]
  y = arr[3]
  alive_status = arr[4]
  sync_img = arr[5]
  sync_img_index = arr[6]
  left_img_index = arr[7]
  right_img_index = arr[8]
  up_img_index = arr[9]
  down_img_index = arr[10]
  player_colour = arr[11]
  tasks_completed = arr[12]
  sabotagelights_sync = arr[13]
  sabotagereactor_sync = arr[14]
  victim_id = arr[15]
  imposter = arr[16]
  emergency_sync = arr[17]
  voted = arr[18]
  got_votes = arr[19]
  emergency_meeting_img_sync = arr[20]
  emergency_meeting_img_sync_report = arr[21]
  victim_id_report = arr[22]
  got_reported = arr[23]
  eject_sync = arr[24]
  eject_img = arr[25]
  latest_chat_msg = arr[26]
  latest_chat_id = arr[27]

  if player_id == 0: return

  if player_id not in minionmap:
     minionmap[player_id] = Minion(player_id)

  minionmap[player_id].x = x
  minionmap[player_id].y = y
  minionmap[player_id].alive_status = alive_status
  minionmap[player_id].sync_img = sync_img
  minionmap[player_id].sync_img_index = sync_img_index
  minionmap[player_id].left_img_index = left_img_index
  minionmap[player_id].right_img_index = right_img_index
  minionmap[player_id].up_img_index = up_img_index
  minionmap[player_id].down_img_index = down_img_index
  minionmap[player_id].player_colour = player_colour
  minionmap[player_id].tasks_completed = tasks_completed
  minionmap[player_id].sabotagelights_sync = sabotagelights_sync
  minionmap[player_id].sabotagereactor_sync = sabotagereactor_sync
  minionmap[player_id].victim_id = victim_id
  minionmap[player_id].imposter = imposter
  minionmap[player_id].emergency_sync = emergency_sync
  minionmap[player_id].voted = voted
  minionmap[player_id].got_votes = got_votes
  minionmap[player_id].emergency_meeting_img_sync = emergency_meeting_img_sync
  minionmap[player_id].emergency_meeting_img_sync_report = emergency_meeting_img_sync_report
  minionmap[player_id].victim_id_report = victim_id_report
  minionmap[player_id].got_reported = got_reported
  minionmap[player_id].eject_sync = eject_sync
  minionmap[player_id].eject_img = eject_img
  minionmap[player_id].latest_chat_msg = latest_chat_msg
  minionmap[player_id].latest_chat_id = latest_chat_id

  broadcastWorld()

def broadcastWorld():
  remove = []
  update = ['player locations']
  for key, value in minionmap.items():
    update.append([value.player_id, value.x, value.y, value.alive_status, value.sync_img, value.sync_img_index, value.left_img_index, value.right_img_index, value.up_img_index, value.down_img_index, value.player_colour, value.tasks_completed, value.sabotagelights_sync, value.sabotagereactor_sync, value.victim_id, value.imposter, value.emergency_sync, value.voted, value.got_votes, value.emergency_meeting_img_sync, value.emergency_meeting_img_sync_report, value.victim_id_report, value.got_reported, value.eject_sync, value.eject_img, value.latest_chat_msg, value.latest_chat_id])

  payload = pickle.dumps(update)
  for i in list(outgoing):
    try:
      i.send(payload)
    except Exception:
      remove.append(i)
      
  for r in remove:
    if r in outgoing:
      outgoing.remove(r)
      if r in client_to_id:
        pid = client_to_id[r]
        if pid in minionmap:
          del minionmap[pid]
        del client_to_id[r]

def runServer():
  server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  server.bind(('', PORT))
  server.listen(10)
  server.setblocking(False)
  
  inputs = [server]
  
  print("Server is listening on port 4321...")
  
  while True:
    readable, writable, exceptional = select.select(inputs, [], [], 0.05)
    for s in readable:
      if s is server:
        conn, addr = s.accept()
        print('Connection address:', addr[0], addr[1])
        conn.setblocking(False)
        inputs.append(conn)
        outgoing.append(conn)
        
        player_id = random.randint(1000, 1000000)
        client_to_id[conn] = player_id
        minionmap[player_id] = Minion(player_id)
        
        try:
          conn.send(pickle.dumps(['id update', player_id]))
        except Exception:
          pass
      else:
        try:
          data = s.recv(BUFFERSIZE)
          if data:
            updateWorld(data)
          else:
            if s in inputs:
              inputs.remove(s)
            if s in outgoing:
              outgoing.remove(s)
            if s in client_to_id:
              pid = client_to_id[s]
              if pid in minionmap:
                del minionmap[pid]
              del client_to_id[s]
            s.close()
        except Exception:
          if s in inputs:
            inputs.remove(s)
          if s in outgoing:
            outgoing.remove(s)
          if s in client_to_id:
            pid = client_to_id[s]
            if pid in minionmap:
              del minionmap[pid]
            del client_to_id[s]
          s.close()

if __name__ == "__main__":
  runServer()