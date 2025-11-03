import socket
import json
import time
from datetime import datetime

HOST = '127.0.0.1'
PORT = 5000

def recv_msg(sock, timeout=10):
    sock.settimeout(timeout)
    # read length
    data = b''
    while len(data) < 4:
        chunk = sock.recv(4 - len(data))
        if not chunk:
            raise ConnectionError('Connection closed while reading length')
        data += chunk
    length = int.from_bytes(data, byteorder='big')
    payload = b''
    while len(payload) < length:
        chunk = sock.recv(length - len(payload))
        if not chunk:
            raise ConnectionError('Connection closed while reading payload')
        payload += chunk
    return json.loads(payload.decode('utf-8'))

def send_msg(sock, msg):
    data = json.dumps(msg).encode('utf-8')
    sock.sendall(len(data).to_bytes(4, byteorder='big'))
    sock.sendall(data)


def now_ts():
    return time.time()


def main():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((HOST, PORT))
    print('Connected to server')

    # receive handshake init
    msg = recv_msg(s)
    print('Received:', msg.get('type'))

    # send handshake response
    resp = {
        'type': 'HANDSHAKE_RESPONSE',
        'payload': {
            'client_id': f'test_client_{int(time.time())}',
            'client_time': datetime.utcnow().isoformat(),
            'metadata': {}
        },
        'timestamp': now_ts(),
        'sequence': 1
    }
    send_msg(s, resp)
    print('Sent HANDSHAKE_RESPONSE')

    # receive handshake complete
    msg = recv_msg(s)
    print('Received:', msg.get('type'))

    # send REGISTER
    reg = {
        'type': 'REGISTER',
        'payload': {
            'client_type': 'test',
            'capabilities': {'heartbeat': True},
            'metadata': {}
        },
        'timestamp': now_ts(),
        'sequence': 1
    }
    send_msg(s, reg)
    print('Sent REGISTER')

    # receive register response
    msg = recv_msg(s)
    print('Received:', msg.get('type'))

    client_id = msg.get('payload', {}).get('config', {}).get('client_id', 'test_client')

    # send several heartbeats
    for i in range(8):
        hb = {
            'type': 'heartbeat',
            'payload': {'client_id': client_id, 'timestamp': now_ts(), 'status': 'active'},
            'timestamp': now_ts(),
            'sequence': i + 1
        }
        try:
            send_msg(s, hb)
            print('Sent heartbeat', i+1)
            # receive response
            resp = recv_msg(s)
            print('Received resp:', resp.get('type'))
        except Exception as e:
            print('Error during heartbeat:', e)
            break
        time.sleep(5)

    # send disconnect
    disc = {'type': 'disconnect', 'payload': {'client_id': client_id}, 'timestamp': now_ts(), 'sequence': 999}
    try:
        send_msg(s, disc)
    except Exception:
        pass
    s.close()
    print('Client finished')

if __name__ == '__main__':
    main()
