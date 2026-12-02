// Forward HEAT connections between a Unix socket and mutually authenticated TLS.
package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"time"
)

const protocol = "perseus-fhe/1"
const handshakeTimeout = 12 * time.Second

type halfConn interface {
	net.Conn
	CloseWrite() error
}

type config struct {
	role, socket, address, name string
	cert, key, peer             string
	connections                 int
}

func parse() (config, error) {
	var cfg config
	flag.StringVar(&cfg.role, "role", "", "client or evaluator")
	flag.StringVar(&cfg.socket, "socket", "", "absolute Unix socket path")
	flag.StringVar(&cfg.address, "address", "", "evaluator TCP address, including port")
	flag.StringVar(&cfg.name, "server-name", "heat-evaluator.invalid", "DNS name in the evaluator certificate")
	flag.StringVar(&cfg.cert, "cert", "", "local public certificate file")
	flag.StringVar(&cfg.key, "key", "", "local private key file")
	flag.StringVar(&cfg.peer, "peer", "", "trusted peer certificate file")
	flag.IntVar(&cfg.connections, "connections", 1, "number of sequential connections to forward")
	flag.Parse()
	if (cfg.role != "client" && cfg.role != "evaluator") || !filepath.IsAbs(cfg.socket) || cfg.address == "" {
		return cfg, errors.New("set -role, -socket and -address")
	}
	if cfg.cert == "" || cfg.key == "" || cfg.peer == "" || cfg.name == "" || flag.NArg() != 0 {
		return cfg, errors.New("set -cert, -key, -peer and -server-name")
	}
	if cfg.connections < 1 {
		return cfg, errors.New("-connections must be positive")
	}
	return cfg, nil
}

func tlsConfig(cfg config) (*tls.Config, error) {
	local, err := tls.LoadX509KeyPair(cfg.cert, cfg.key)
	if err != nil {
		return nil, err
	}
	peer, err := os.ReadFile(cfg.peer)
	if err != nil {
		return nil, err
	}
	trusted := x509.NewCertPool()
	if !trusted.AppendCertsFromPEM(peer) {
		return nil, errors.New("peer file contains no certificate")
	}
	secure := &tls.Config{
		Certificates:           []tls.Certificate{local},
		MinVersion:             tls.VersionTLS13,
		NextProtos:             []string{protocol},
		SessionTicketsDisabled: true,
	}
	if cfg.role == "evaluator" {
		secure.ClientAuth = tls.RequireAndVerifyClientCert
		secure.ClientCAs = trusted
	} else {
		secure.RootCAs = trusted
		secure.ServerName = cfg.name
	}
	return secure, nil
}

func emit(fields any) error {
	return json.NewEncoder(os.Stdout).Encode(fields)
}

func authenticate(conn *tls.Conn) error {
	ctx, cancel := context.WithTimeout(context.Background(), handshakeTimeout)
	defer cancel()
	if err := conn.HandshakeContext(ctx); err != nil {
		return err
	}
	if conn.ConnectionState().NegotiatedProtocol != protocol {
		return errors.New("peer did not negotiate the HEAT transport protocol")
	}
	return nil
}

func acceptPeer(listener net.Listener, secure *tls.Config) (*tls.Conn, error) {
	for {
		incoming, err := listener.Accept()
		if err != nil {
			return nil, err
		}
		conn := tls.Server(incoming, secure)
		if err := authenticate(conn); err != nil {
			conn.Close()
			fmt.Fprintln(os.Stderr, "rejected unauthenticated connection")
			continue
		}
		return conn, nil
	}
}

func relay(local, peer halfConn) error {
	type result struct {
		towardPeer bool
		bytes      int64
		err        error
	}
	traffic := make(chan result, 2)
	copyStream := func(dst, src halfConn, towardPeer bool) {
		n, err := io.CopyBuffer(dst, src, make([]byte, 256<<10))
		if err == nil {
			err = dst.CloseWrite()
		}
		traffic <- result{towardPeer, n, err}
	}
	go copyStream(peer, local, true)
	go copyStream(local, peer, false)
	stats := map[string]int64{}
	var first error
	for range 2 {
		next := <-traffic
		label := "from_peer_bytes"
		if next.towardPeer {
			label = "to_peer_bytes"
		}
		stats[label] = next.bytes
		if first == nil && next.err != nil {
			first = next.err
			local.Close()
			peer.Close()
		}
	}
	if first != nil {
		return first
	}
	return emit(stats)
}

func forwardEvaluator(listener net.Listener, cfg config, secure *tls.Config, last bool) error {
	peer, err := acceptPeer(listener, secure)
	if err != nil {
		return err
	}
	defer peer.Close()
	if last {
		listener.Close()
	}
	local, err := net.DialUnix("unix", nil, &net.UnixAddr{Name: cfg.socket, Net: "unix"})
	if err != nil {
		return err
	}
	defer local.Close()
	return relay(local, peer)
}

func forwardClient(listener *net.UnixListener, cfg config, secure *tls.Config) error {
	local, err := listener.AcceptUnix()
	if err != nil {
		return err
	}
	defer local.Close()
	dialer := net.Dialer{Timeout: handshakeTimeout}
	incoming, err := dialer.Dial("tcp", cfg.address)
	if err != nil {
		return err
	}
	peer := tls.Client(incoming, secure)
	defer peer.Close()
	if err := authenticate(peer); err != nil {
		return err
	}
	return relay(local, peer)
}

func run(cfg config, secure *tls.Config) error {
	if cfg.role == "evaluator" {
		listener, err := net.Listen("tcp", cfg.address)
		if err != nil {
			return err
		}
		defer listener.Close()
		if err := emit(map[string]string{"listening": listener.Addr().String()}); err != nil {
			return err
		}
		for i := range cfg.connections {
			if err := forwardEvaluator(listener, cfg, secure, i+1 == cfg.connections); err != nil {
				return err
			}
		}
		return nil
	}

	listener, err := net.ListenUnix("unix", &net.UnixAddr{Name: cfg.socket, Net: "unix"})
	if err != nil {
		return err
	}
	defer listener.Close()
	if err := os.Chmod(cfg.socket, 0o600); err != nil {
		return err
	}
	if err := emit(map[string]string{"listening": cfg.socket}); err != nil {
		return err
	}
	for range cfg.connections {
		if err := forwardClient(listener, cfg, secure); err != nil {
			return err
		}
	}
	return nil
}

func main() {
	cfg, err := parse()
	if err == nil {
		var secure *tls.Config
		secure, err = tlsConfig(cfg)
		if err == nil {
			err = run(cfg, secure)
		}
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
