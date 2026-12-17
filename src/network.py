import socket
import os
import struct
import cv2
from pathlib import Path
from utils import Colors
import time
import numpy as np
from cabo_tracker import CaboTracker

def send_tcp_frame(sock: socket.socket, frame: np.ndarray, quality: int = 95):
    """
    Codifica (JPEG) e envia um frame (com cabeçalho de tamanho)
    através de um socket TCP.

    Levanta uma exceção (BrokenPipeError, etc.) se a conexão falhar.

    Args:
        sock (socket.socket): O socket de conexão TCP ativo.
        frame (np.ndarray): O frame de imagem (array NumPy BGR) a ser enviado.
        quality (int): A qualidade do JPEG (0-100).
    """
    if not sock:
        # Se a rede estiver desabilitada (sock is None), não faz nada.
        return

    # 1. Codifica o frame em formato JPEG para compressão
    # Isso reduz o tamanho da imagem antes de enviar pela rede.
    _, encoded_image = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    
    # 2. Converte o array numpy diretamente para bytes (Zero Copy overhead)
    data = encoded_image.tobytes()
    
    # 3. Prepara o cabeçalho de tamanho (4 bytes, unsigned int)
    # Isso informa ao receptor (PC) exatamente quantos bytes ele deve esperar.
    message_size = struct.pack("!I", len(data))
    
    # 4. Envia o tamanho da mensagem (cabeçalho) + os dados (payload)
    # sendall garante que todos os bytes sejam enviados.
    sock.sendall(message_size + data)

def pi_socket(pi_port):
    # Se a rede estiver habilitada, a Pi atua como Servidor
    try:
        host = '0.0.0.0'
        port = pi_port
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind((host, port))
        server_sock.listen(1)
        
        print(f"[{Colors.CYAN}Servidor{Colors.RESET}] Aguardando conexão do PC em {host}:{port}...")
        conn, addr = server_sock.accept()
        print(f"[{Colors.GREEN}Servidor{Colors.RESET}] Conexão estabelecida com {addr}.")
        return conn, server_sock
    except Exception as e:
        print(f"[{Colors.RED}Erro{Colors.RESET}] Falha ao iniciar o servidor: {e}. Rodando em modo Offline.")
        return None, None

def pi_connect(pi_ip, pi_port):
        while True: # Loop de retry da conexão principal
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2.0) # Timeout para a tentativa de conexão
                print(f"[{Colors.CYAN}Rede-PC{Colors.RESET}] Conectando à Pi em {pi_ip}:{pi_port}...")
                sock.connect((pi_ip, pi_port))
                print(f"[{Colors.GREEN}Rede-PC{Colors.RESET}] Conexão principal estabelecida.")
                return sock # Sucesso, sai do loop de retry
            except (ConnectionRefusedError, socket.timeout, socket.gaierror) as e:
                print(f"[{Colors.RED}Rede-PC{Colors.RESET}] Falha ao conectar ({e}). A Pi está escutando? Tentando novamente em 3s...")
                time.sleep(3)

# Função para receber todas as imagens e salvar
def receive_all_images_and_save(num_images: int, save_path: Path, sock: socket.socket):
    """
    Recebe frames por UDP, exibe todos os frames completos
    e salva 1 a cada SAVE_INTERVAL_S.

    O TCP continua sendo utilizado para controle:
    P, ACK, C, H e Q.

    Retorna:
      número de imagens salvas;
      "DISCONNECTED" em caso de falha de rede.
    """

    import threading
    import queue
    import socket
    import struct
    import time
    import math

    SAVE_INTERVAL_S = 0.2

    UDP_PORT = 5009
    UDP_HEADER = struct.Struct("!2sIHHI")
    UDP_MAGIC = b"JP"

    # Deve corresponder aos parâmetros do firmware ESP32-P4.
    UDP_DATAGRAM_MAX = 1200
    UDP_PAYLOAD_SIZE = UDP_DATAGRAM_MAX - UDP_HEADER.size

    FRAME_TIMEOUT_S = 1.0
    MAX_PENDING_FRAMES = 20
    MAX_IMAGE_SIZE = 500_000

    save_path.mkdir(parents=True, exist_ok=True)

    if not sock:
        print(f"[{Colors.RED}Erro{Colors.RESET}] Conexão de rede não estabelecida.")
        return "DISCONNECTED"

    # ==================================================
    # SOCKET UDP
    # ==================================================

    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    udp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)

    try:
        # Importante: abrir UDP antes do handshake P.
        udp_sock.bind(("", UDP_PORT))
        udp_sock.settimeout(0.05)

        print(f"[UDP-PC] Escutando na porta {UDP_PORT}.")
        print(f"[UDP-PC] Buffer de recepção configurado: 4 MB.")
        print(f"[UDP-PC] Payload máximo por datagrama: {UDP_PAYLOAD_SIZE} bytes.")

    except OSError as e:
        udp_sock.close()
        print(f"[{Colors.RED}UDP{Colors.RESET}] Falha ao abrir socket UDP: {e}")
        return "DISCONNECTED"

    # ==================================================
    # HANDSHAKE TCP
    # ==================================================

    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)

    command = b"P"
    ack_received = False

    while not ack_received:
        try:
            print(f"[{Colors.CYAN}SYNC-PC{Colors.RESET}] Enviando comando 'P' para a ESP...")

            sock.sendall(command)
            sock.settimeout(10.0)

            response = sock.recv(4).decode().strip()

            if response == "ACK":
                print(f"[{Colors.GREEN}SYNC{Colors.RESET}] Confirmação ACK recebida.")
                ack_received = True
            else:
                print(f"[{Colors.YELLOW}SYNC{Colors.RESET}] Resposta inválida: {response}")
                time.sleep(3)

        except (ConnectionRefusedError, socket.timeout) as e:
            print(f"[{Colors.RED}SYNC-PC{Colors.RESET}] Falha ao sincronizar 'P': {e}")

        except Exception as e:
            udp_sock.close()
            print(f"[{Colors.RED}SYNC-PC{Colors.RESET}] Erro inesperado: {e}")
            return "DISCONNECTED"

    print(f"{Colors.GREEN}Recebendo {num_images} imagens via UDP...{Colors.RESET}")
    print(f"{Colors.GREEN}Pressione '{Colors.CYAN}c{Colors.RESET}' para iniciar a coleta.")
    print(f"{Colors.GREEN}Pressione '{Colors.CYAN}q{Colors.RESET}' para finalizar.{Colors.RESET}")

    # ==================================================
    # ESTADO COMPARTILHADO
    # ==================================================

    sock.settimeout(3.0)

    send_lock = threading.Lock()
    frame_lock = threading.Lock()

    stop_evt = threading.Event()
    saving_evt = threading.Event()
    done_evt = threading.Event()

    state = {
        "latest_jpeg": None,
        "latest_seq": 0,

        "enqueued": 0,
        "saved": 0,

        "net_error": False,
        "user_quit": False,

        "next_save_t": 0.0,

        # Estatísticas gerais UDP.
        "udp_received": 0,
        "udp_complete": 0,
        "udp_invalid": 0,
        "udp_duplicates": 0,

        # Frames incompletos descartados.
        "udp_timeout_frames": 0,
        "udp_capacity_drops": 0,
        "udp_invalid_frames": 0,

        # Fragmentos dos frames incompletos.
        "udp_incomplete_expected": 0,
        "udp_incomplete_received": 0,
        "udp_incomplete_missing": 0,

        "udp_pending": 0
    }

    save_q = queue.Queue()

    # Guarda os fragmentos de cada imagem.
    pending_frames = {}

    # ==================================================
    # ENVIO DE COMANDOS TCP
    # ==================================================

    def send_byte(b: bytes):
        with send_lock:
            sock.sendall(b)

    # ==================================================
    # REGISTRO DE FRAMES INCOMPLETOS
    # ==================================================

    def register_incomplete_frame(frame, reason):
        expected = frame["total"]
        received = frame["received"]
        missing = expected - received

        state["udp_incomplete_expected"] += expected
        state["udp_incomplete_received"] += received
        state["udp_incomplete_missing"] += missing

        if reason == "timeout":
            state["udp_timeout_frames"] += 1

        elif reason == "capacity":
            state["udp_capacity_drops"] += 1

        elif reason == "invalid":
            state["udp_invalid_frames"] += 1

    # ==================================================
    # LIMPEZA DE FRAMES INCOMPLETOS
    # ==================================================

    def remove_expired_frames():
        now = time.monotonic()

        expired = [
            frame_id
            for frame_id, frame in pending_frames.items()
            if now - frame["created"] > FRAME_TIMEOUT_S
        ]

        for frame_id in expired:
            frame = pending_frames.pop(frame_id)
            register_incomplete_frame(frame, "timeout")

        state["udp_pending"] = len(pending_frames)

    # ==================================================
    # RECEPÇÃO E RECONSTRUÇÃO UDP
    # ==================================================

    def receiver_loop():
        try:
            while not stop_evt.is_set():

                try:
                    packet, address = udp_sock.recvfrom(2048)

                except socket.timeout:
                    remove_expired_frames()
                    continue

                except OSError:
                    if not stop_evt.is_set():
                        state["net_error"] = True
                    break

                state["udp_received"] += 1

                # --------------------------------------
                # Verificação do tamanho do datagrama
                # --------------------------------------

                if len(packet) < UDP_HEADER.size or len(packet) > UDP_DATAGRAM_MAX:
                    state["udp_invalid"] += 1
                    continue

                # --------------------------------------
                # Verificação do cabeçalho
                # --------------------------------------

                magic, frame_id, frag_idx, frag_count, total_len = UDP_HEADER.unpack_from(packet)

                if magic != UDP_MAGIC:
                    state["udp_invalid"] += 1
                    continue

                if frag_count == 0 or frag_idx >= frag_count or total_len == 0 or total_len > MAX_IMAGE_SIZE:
                    state["udp_invalid"] += 1
                    continue

                # --------------------------------------
                # Validação da estrutura dos fragmentos
                # --------------------------------------

                expected_frag_count = math.ceil(total_len / UDP_PAYLOAD_SIZE)

                if frag_count != expected_frag_count:
                    state["udp_invalid"] += 1
                    continue

                fragment = packet[UDP_HEADER.size:]

                expected_fragment_size = min(
                    UDP_PAYLOAD_SIZE,
                    total_len - frag_idx * UDP_PAYLOAD_SIZE
                )

                if len(fragment) != expected_fragment_size:
                    state["udp_invalid"] += 1
                    continue

                # --------------------------------------
                # Criação da estrutura do frame
                # --------------------------------------

                if frame_id not in pending_frames:

                    # Evita acumular imagens antigas.
                    if len(pending_frames) >= MAX_PENDING_FRAMES:
                        oldest_id = min(
                            pending_frames,
                            key=lambda k: pending_frames[k]["created"]
                        )

                        oldest_frame = pending_frames.pop(oldest_id)
                        register_incomplete_frame(oldest_frame, "capacity")

                    pending_frames[frame_id] = {
                        "total": frag_count,
                        "size": total_len,
                        "parts": [None] * frag_count,
                        "received": 0,
                        "created": time.monotonic()
                    }

                frame = pending_frames[frame_id]

                # --------------------------------------
                # Consistência dos metadados
                # --------------------------------------

                if frame["total"] != frag_count or frame["size"] != total_len:
                    pending_frames.pop(frame_id)
                    register_incomplete_frame(frame, "invalid")
                    state["udp_invalid"] += 1
                    state["udp_pending"] = len(pending_frames)
                    continue

                # --------------------------------------
                # Ignora fragmentos duplicados
                # --------------------------------------

                if frame["parts"][frag_idx] is not None:
                    state["udp_duplicates"] += 1
                    remove_expired_frames()
                    continue

                frame["parts"][frag_idx] = fragment
                frame["received"] += 1

                # --------------------------------------
                # Aguarda todos os fragmentos
                # --------------------------------------

                if frame["received"] < frame["total"]:
                    remove_expired_frames()
                    continue

                # Reconstrói o JPEG.
                jpeg = b"".join(frame["parts"])

                pending_frames.pop(frame_id)

                state["udp_pending"] = len(pending_frames)

                if len(jpeg) != total_len:
                    state["udp_invalid"] += 1
                    continue

                # --------------------------------------
                # Atualiza imagem mais recente
                # --------------------------------------

                with frame_lock:
                    state["latest_jpeg"] = jpeg
                    state["latest_seq"] += 1

                state["udp_complete"] += 1

                # --------------------------------------
                # Enfileira imagens para salvamento
                # --------------------------------------

                if saving_evt.is_set() and state["enqueued"] < num_images:
                    now = time.monotonic()

                    if now >= state["next_save_t"]:
                        save_q.put(jpeg)
                        state["enqueued"] += 1

                        if now - state["next_save_t"] > SAVE_INTERVAL_S:
                            state["next_save_t"] = now + SAVE_INTERVAL_S
                        else:
                            state["next_save_t"] += SAVE_INTERVAL_S

                remove_expired_frames()

        except Exception as e:
            if not stop_evt.is_set():
                print(f"{Colors.RED}[UDP-RECV] Erro na recepção: {e}{Colors.RESET}")
                state["net_error"] = True

        finally:
            if not stop_evt.is_set():
                stop_evt.set()

    # ==================================================
    # HEARTBEAT TCP
    # ==================================================

    def heartbeat_loop():
        while not stop_evt.is_set():
            try:
                send_byte(b"H")

            except Exception as e:
                if not stop_evt.is_set():
                    print(f"{Colors.RED}[HEARTBEAT] Erro: {e}{Colors.RESET}")
                    state["net_error"] = True

                stop_evt.set()
                break

            stop_evt.wait(0.1)

    # ==================================================
    # SALVAMENTO DAS IMAGENS
    # ==================================================

    def saver_loop():
        while True:
            data = save_q.get()

            if data is None:
                save_q.task_done()
                break

            try:
                img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)

                if img is not None:
                    img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)

                    filename = save_path / f"img_{state['saved']:04d}.jpg"

                    cv2.imwrite(str(filename), img)

                    state["saved"] += 1

                    print(f"{Colors.GREEN}Salvo {state['saved']}/{num_images}{Colors.RESET}")

                    if state["saved"] >= num_images:
                        done_evt.set()

                else:
                    print(f"{Colors.YELLOW}Frame recebido, mas JPEG inválido.{Colors.RESET}")

            except Exception as e:
                print(f"{Colors.RED}Erro ao salvar: {e}{Colors.RESET}")

            finally:
                save_q.task_done()

    # ==================================================
    # INICIALIZAÇÃO DAS THREADS
    # ==================================================

    t_rx = threading.Thread(target=receiver_loop, name="udp_rx", daemon=True)
    t_hb = threading.Thread(target=heartbeat_loop, name="tcp_hb", daemon=True)
    t_sv = threading.Thread(target=saver_loop, name="saver", daemon=True)

    t_rx.start()
    t_hb.start()
    t_sv.start()

    # ==================================================
    # LOOP PRINCIPAL: EXIBIÇÃO + TECLADO
    # ==================================================

    last_seq = 0
    saving_started = False

    last_stats = time.monotonic()

    try:
        while not stop_evt.is_set():

            with frame_lock:
                seq = state["latest_seq"]
                jpeg = state["latest_jpeg"]

            if seq != last_seq and jpeg is not None:
                last_seq = seq

                img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)

                if img is not None:
                    img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA)
                    cv2.imshow("Recepcao de Imagens - UDP", img)

            key = cv2.waitKey(5) & 0xFF

            # --------------------------------------
            # Início da coleta
            # --------------------------------------

            if key == ord("c") and not saving_started:
                try:
                    send_byte(b"C")

                except Exception as e:
                    print(f"{Colors.RED}Falha ao iniciar coleta: {e}{Colors.RESET}")
                    state["net_error"] = True
                    break

                saving_started = True
                state["next_save_t"] = 0.0
                saving_evt.set()

                print(
                    f"{Colors.GREEN}[Coleta-PC] Iniciando salvamento de "
                    f"{num_images} imagens (1 a cada {int(SAVE_INTERVAL_S * 1000)} ms)."
                    f"{Colors.RESET}"
                )

            # --------------------------------------
            # Encerramento manual
            # --------------------------------------

            elif key == ord("q"):
                print(f"{Colors.YELLOW}Saindo...{Colors.RESET}")
                state["user_quit"] = True
                break

            # --------------------------------------
            # Estatísticas UDP
            # --------------------------------------

            now = time.monotonic()

            if now - last_stats >= 2.0:
                expected = state["udp_incomplete_expected"]
                received = state["udp_incomplete_received"]
                missing = state["udp_incomplete_missing"]

                loss_pct = (missing / expected * 100) if expected else 0.0

                incomplete_frames = (
                    state["udp_timeout_frames"]
                    + state["udp_capacity_drops"]
                    + state["udp_invalid_frames"]
                )

                avg_received = (
                    received / incomplete_frames
                    if incomplete_frames else 0.0
                )

                print(
                    f"[UDP-PC] Datagramas: {state['udp_received']} | "
                    f"Completos: {state['udp_complete']} | "
                    f"Timeout: {state['udp_timeout_frames']} | "
                    f"Limite: {state['udp_capacity_drops']} | "
                    f"Inválidos: {state['udp_invalid']} | "
                    f"Pendentes: {state['udp_pending']}"
                )

                print(
                    f"[UDP-ANALISE] Fragmentos esperados: {expected} | "
                    f"Recebidos: {received} | "
                    f"Ausentes: {missing} | "
                    f"Perda estimada: {loss_pct:.2f}% | "
                    f"Média recebida/frame incompleto: {avg_received:.1f}"
                )

                print(
                    f"[UDP-ANALISE] Duplicados: {state['udp_duplicates']} | "
                    f"Frames incompletos: {incomplete_frames} | "
                    f"Frames descartados por inconsistência: {state['udp_invalid_frames']}"
                )

                last_stats = now

            # --------------------------------------
            # Coleta concluída
            # --------------------------------------

            if done_evt.is_set():
                print(f"{Colors.YELLOW}Coleta finalizada ({num_images} imagens salvas).{Colors.RESET}")
                break

    finally:
        saving_evt.clear()

        # Encerra coleta pelo TCP.
        try:
            send_byte(b"Q")
        except Exception:
            pass

        stop_evt.set()

        # Desbloqueia a recepção UDP.
        try:
            udp_sock.close()
        except OSError:
            pass

        # Espera o salvamento terminar.
        save_q.put(None)

        t_sv.join(timeout=30)
        t_rx.join(timeout=2)
        t_hb.join(timeout=1)

        cv2.destroyAllWindows()

    # ==================================================
    # RESULTADO
    # ==================================================

    saved = state["saved"]

    print(f"{Colors.GREEN}{saved} imagens salvas em {save_path}.{Colors.RESET}")

    print(
        f"[UDP-RESUMO] Datagramas recebidos: {state['udp_received']} | "
        f"Frames completos: {state['udp_complete']}"
    )

    print(
        f"[UDP-RESUMO] Expirados: {state['udp_timeout_frames']} | "
        f"Descartados por limite: {state['udp_capacity_drops']} | "
        f"Descartados por inconsistência: {state['udp_invalid_frames']}"
    )

    print(
        f"[UDP-RESUMO] Inválidos: {state['udp_invalid']} | "
        f"Duplicados: {state['udp_duplicates']} | "
        f"Pendentes: {state['udp_pending']}"
    )

    expected = state["udp_incomplete_expected"]
    received = state["udp_incomplete_received"]
    missing = state["udp_incomplete_missing"]

    loss_pct = (missing / expected * 100) if expected else 0.0

    print(
        f"[UDP-RESUMO] Fragmentos esperados: {expected} | "
        f"Recebidos: {received} | "
        f"Ausentes: {missing} | "
        f"Perda estimada nos frames incompletos: {loss_pct:.2f}%"
    )

    if state["net_error"]:
        print(f"{Colors.RED}Coleta interrompida por falha de rede ({saved} imagens salvas).{Colors.RESET}")
        return "DISCONNECTED"

    if saved == 0:
        print(f"{Colors.RED}Nenhuma imagem foi coletada.{Colors.RESET}")
        return 0

    if saved < num_images:
        print(
            f"{Colors.YELLOW}Coleta parcial: {saved}/{num_images}. "
            f"Seguindo com o que foi salvo.{Colors.RESET}"
        )

    return saved


# Função para enviar o modelo
def send_model_to_pi(openvino_dir: Path, sock: socket.socket):
    """
    Envia model.xml + model.bin para a Raspberry Pi via socket TCP.

    Args:
        openvino_dir (Path): Pasta onde estão model.xml e model.bin.
        config (dict): O dicionário de configuração principal (usa pi_ip, pi_port).
    """
    files_to_send = [openvino_dir / "model.xml", openvino_dir / "model.bin"]

    for file_path in files_to_send:
        if not file_path.exists():
            print(f"{Colors.RED}Erro: Arquivo não encontrado em {file_path}{Colors.RESET}")
            return

    try:
        # --- 1. HANDSHAKE 'R' ---
        print(f"[{Colors.CYAN}SYNC-PC{Colors.RESET}] Enviando handshake 'R' para a Pi...")
        sock.sendall(b'R')
        
        sock.settimeout(10.0) # Espera no máximo 10s pelo ACK da Pi
        response = sock.recv(3).decode().strip()
        
        if response != "ACK":
            print(f"[{Colors.RED}SYNC-PC{Colors.RESET}] Resposta inválida: {response}. Cancelando envio.")
            return
            
        print(f"[{Colors.GREEN}SYNC{Colors.RESET}] ACK recebido! Iniciando transferência dos arquivos...")
        sock.settimeout(None) # Remove timeout para não cortar o envio de arquivos grandes

        # --- 2. ENVIO DOS ARQUIVOS ---
        sock.sendall(struct.pack("!I", len(files_to_send)))
        
        # 3. Envia o arquivo em blocos diretamente do disco
        for file_path in files_to_send:
            file_size = os.path.getsize(file_path)
            header = f"{file_path.name}|{file_size}".encode()
            sock.sendall(struct.pack("!I", len(header)) + header)

            print(f"Iniciando envio do arquivo '{file_path.name}' ({file_size} bytes)...")
            with open(file_path, 'rb') as f:
                while True:
                    bytes_read = f.read(4096)
                    if not bytes_read:
                        break
                    sock.sendall(bytes_read)
                    
            print(f"{Colors.GREEN}'{file_path.name}' enviado com sucesso! Tamanho: {file_size} bytes.{Colors.RESET}")

        print(f"{Colors.GREEN}Modelo enviado com sucesso! Tamanho: {file_size} bytes.{Colors.RESET}")
        
    except Exception as e:
        print(f"{Colors.RED}Erro ao enviar o modelo: {e}{Colors.RESET}")

def receive_model_from_pc(sock: socket.socket, output_dir: str):
    """
    Escuta por um pacote de modelo e configurações, salva o modelo
    e retorna as configurações para o script principal.

    Args:
        server_port (int): A porta TCP para escutar.
        output_dir (str): O diretório onde o arquivo do modelo será salvo.

    Returns:
        dict: Um dicionário com as configurações recebidas ou None em caso de falha.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        print(f"\n[{Colors.CYAN}SYNC-PI{Colors.RESET}] Aguardando handshake 'R' do PC (pode demorar devido ao treino)...")
        
        # --- 1. HANDSHAKE (Espera bloqueante direta) ---
        sock.settimeout(None) # O código congela aqui naturalmente até o PC enviar algo
        
        command_bytes = sock.recv(1)
        if not command_bytes:
            print(f"[{Colors.RED}Rede{Colors.RESET}] PC desconectou durante a espera.")
            return None
        
        command = command_bytes.decode().strip()
        
        # Avalia o que recebeu:
        if command == 'R':
            print(f"\n[{Colors.GREEN}SYNC{Colors.RESET}] Comando 'R' recebido. Enviando ACK...")
            sock.sendall(b'ACK')
        else:
            print(f"[{Colors.RED}SYNC-ERRO{Colors.RESET}] Esperava 'R', mas recebeu o comando '{command}'. Abortando receção do modelo.")
            sock.sendall(b'NAK')
            return None # Sai da função imediatamente, retornando None

        start_time = time.time()

        # 1. Recebe o tamanho do cabeçalho
        num_files_data = sock.recv(4)
        if not num_files_data:
            print(f"{Colors.RED}Erro: Conexão encerrada antes de receber o cabeçalho.{Colors.RESET}")
            return None
        num_files = struct.unpack("!I", num_files_data)[0]

        xml_path = None
        for _ in range(num_files):
            header_size = struct.unpack("!I", sock.recv(4))[0]
            header = sock.recv(header_size).decode().split('|')
            filename, file_size = header[0], int(header[1])

            file_path = output_path / filename
            bytes_received = 0
            print(f"{Colors.BLUE}Recebendo '{filename}': 0.00% [0 / {file_size//1024} KB]{Colors.RESET}", end="\r")
            with open(file_path, 'wb') as f:
                while bytes_received < file_size:
                    a_ler = min(4096, file_size - bytes_received)
                    chunk = sock.recv(a_ler)
                    if not chunk:
                        break
                    f.write(chunk)
                    bytes_received += len(chunk)
                    if bytes_received % 102400 == 0 or bytes_received == file_size:
                        progress = (bytes_received / file_size) * 100
                        print(f"{Colors.BLUE}Recebendo '{filename}': {progress:.2f}% "
                                f"[{bytes_received//1024} / {file_size//1024} KB]{Colors.RESET}", end="\r")

            if bytes_received != file_size:
                print(f"\n{Colors.YELLOW}Aviso: '{filename}' incompleto ({bytes_received}/{file_size} bytes).{Colors.RESET}")
                return None

            print(f"\n{Colors.GREEN}'{filename}' recebido com sucesso!{Colors.RESET}")
            if filename == "model.xml":
                xml_path = file_path

        receive_time = time.time() - start_time
        print(f"{Colors.GREEN}Todos os arquivos recebidos em {receive_time:.2f}s!{Colors.RESET}")
        return xml_path

    except Exception as e:
        print(f"{Colors.RED}Erro ao receber o modelo via TCP: {e}{Colors.RESET}")
        return None
    
def live_inference_rasp_to_pc(picam2, conn, image_size, anomaly_output = None, move_output = None):
    """
    Captura frames, envia para um PC para inferência e recebe o resultado.

    Args:
        picam2 (Picamera2): Instância da câmera já configurada e iniciada.
        pc_ip (str): Endereço IP do PC.
        pc_port (int): A porta TCP do servidor no PC.
        image_size (int): Tamanho da imagem para captura.
        timeout (int): Tempo máximo em segundos para esperar pela resposta do PC.
    """

    if conn:
        print(f"[{Colors.CYAN}Coleta{Colors.RESET}] Aguardando comando de INÍCIO DA INFERÊNCIA ('M')...")

        try:
            conn.settimeout(None) # Espera indefinidamente pelo comando da fase
            command_bytes = conn.recv(1)
            if not command_bytes: raise ConnectionResetError("PC Desconectou")
            
            command = command_bytes.decode().strip()

            if command == "M":
                conn.sendall(b'ACK')
                print(f"[{Colors.GREEN}SYNC{Colors.RESET}] Comando 'M' recebido. Iniciando inferência.")
            else:
                conn.sendall(b'NACK')
                print(f"[{Colors.RED}SYNC{Colors.RESET}] Dessincronização! Comando '{command}' recebido. Saindo da coleta.")
                return "DISCONNECTED" # Falha na sincronização
        except (ConnectionResetError, BrokenPipeError, socket.timeout) as e:
            print(f"[{Colors.RED}Rede{Colors.RESET}] Conexão perdida durante a sincronização: {e}")
            return "DISCONNECTED"

    if move_output:
        print(f"[{Colors.YELLOW}ROBÔ{Colors.RESET}] Enviando sinal: MOVER")
        move_output.on()     

    try:       
        picam2.start()
        tracker = CaboTracker(crop_output_size=image_size)
        
        while True:
            # 1. Captura o frame da câmera
            start_time = time.time()
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            frame_bgr = tracker.track(frame_bgr)
            

            send_tcp_frame(conn, frame_bgr)

            # 4. Espera a resposta do PC
            conn.settimeout(5.0)
            try:
                response_bytes = conn.recv(1)
                if not response_bytes:
                    print(f"{Colors.YELLOW}Conexão encerrada pelo PC.{Colors.RESET}")
                    break
                
                if response_bytes ==b'P':
                    if move_output: 
                        status = f"{Colors.YELLOW}Pausado{Colors.RESET}"
                        move_output.off()
                elif response_bytes == b'A':
                    status = f"{Colors.RED}ANOMALIA DETECTADA!{Colors.RESET}"
                    
                    if anomaly_output:
                        anomaly_output.on()   # Liga
                        time.sleep(0.2)       # <--- ADICIONE ESTE PEQUENO SLEEP (Dá tempo hábil para a ESP ler)
                        anomaly_output.off()  # Desliga
                        print(f"[{Colors.RED}GPIO{Colors.RESET}] Sinal HIGH (ANOMALIA) enviado para o pino GPIO {anomaly_output.pin.number}.")

                    else:
                        print(f"[{Colors.YELLOW}GPIO{Colors.RESET}] Aviso: Sinal não enviado (Inicialização do pino falhou).")
                elif response_bytes == b'N':
                    status = f"{Colors.GREEN}NORMAL{Colors.RESET}"
                    if move_output: move_output.on() # Continua andando
                    if anomaly_output: anomaly_output.off()
                    print(f"[{Colors.GREEN}GPIO{Colors.RESET}] Sinal LOW (NORMAL) enviado para o pino GPIO {anomaly_output.pin.number}.")
                    
                elif response_bytes == b'Q':
                    break
                else:
                    print(f"[{Colors.RED}Dessincronização!{Colors.RESET}] Resposta inválida recebida do PC: {response_bytes}")
                    print(f"[{Colors.RED}Erro{Colors.RESET}] O PC pode estar em uma fase diferente. Encerrando inferência.")
                    return 'DISCONNECTED'

                end_time = time.time()
                print(f"Inferência concluída em {(end_time - start_time):.2f}s. Status: {status}")
            
            except socket.timeout:
                print(f"{Colors.YELLOW}Tempo limite excedido. O PC não respondeu.{Colors.RESET}")
                continue
            
            except Exception as e:
                print(f"{Colors.RED}Erro durante a comunicação: {e}. Encerrando...{Colors.RESET}")
                return "DISCONNECTED"
    
    except ConnectionRefusedError:
        print(f"{Colors.RED}Erro: Conexão recusada.")
    except socket.timeout:
        print(f"{Colors.RED}Erro: Tempo limite excedido ao tentar conectar ao PC.{Colors.RESET}")
    except KeyboardInterrupt:
        print(f"{Colors.YELLOW}Ctrl+C detectado. Encerrando...{Colors.RESET}")

def receive_and_process_data(sock):
    """
    Recebe o stream TCP de frames processados e mapas de calor vindos da Raspberry Pi,
    exibindo a visualização combinada em tempo real no PC.
    """
    if not sock:
        print(f"[{Colors.RED}Erro{Colors.RESET}] Socket TCP inválido para recepção.")
        return

    sock.settimeout(None)

    print(f"\n{Colors.GREEN}{Colors.BOLD}--- Servidor de Visualização TCP (PC) Iniciado ---{Colors.RESET}")
    print(f"Pressione {Colors.YELLOW}'q'{Colors.RESET} na janela do OpenCV para encerrar.\n")
    try:
        while True:
            # 1. Recebe o tamanho do frame enviado pela Raspberry Pi (4 bytes)
            message_size_data = sock.recv(4)
            if not message_size_data:
                print(f"[{Colors.YELLOW}Rede{Colors.RESET}] A Raspberry Pi encerrou a conexão.")
                break
                
            message_size = struct.unpack("!I", message_size_data)[0]

            # 2. Recebe os bytes exatos do frame JPEG comprimido
            image_data = bytearray()
            while len(image_data) < message_size:
                packet = sock.recv(min(message_size - len(image_data), 4096))
                if not packet:
                    break
                image_data.extend(packet)

            if not image_data:
                break

            # 3. Decodifica os bytes JPEG de volta para matriz numpy (OpenCV BGR)
            np_arr = np.frombuffer(image_data, dtype=np.uint8)
            combined_frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if combined_frame is None:
                continue

            combined_frame = cv2.resize(combined_frame, (640*2, 640), interpolation=cv2.INTER_LINEAR)
            
            # 4. Exibe a janela de visualização em tempo real no PC
            cv2.imshow("Inferencia Nativa - Raspberry Pi (Original | Mapa de Calor)", combined_frame)

            # 5. Verifica se o operador apertou 'q' para sair
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print(f"{Colors.YELLOW}Encerrando visualização a pedido do usuário...{Colors.RESET}")
                try:
                    sock.sendall(b'Q') # Avisa a Pi para parar
                except Exception:
                    pass
                break

    except (ConnectionResetError, BrokenPipeError):
        print(f"\n{Colors.RED}Conexão perdida com a Raspberry Pi.{Colors.RESET}")
    except Exception as e:
        print(f"\n{Colors.RED}Erro inesperado no PC: {e}{Colors.RESET}")
    finally:
        cv2.destroyAllWindows()
        print(f"{Colors.CYAN}Janelas do OpenCV fechadas e recursos liberados.{Colors.RESET}")