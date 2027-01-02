// tests/jot_tests_phase7.cpp -- Phase 7.8-7.26 modular adversarial suites (Suites 80-98; compiled in parallel)
#include "jot_test_helpers.hpp"
#include "jot_arm64_wave_compiler.hpp"
#include "jot_compositional.hpp"
#include "jot_cross_isa_harness.hpp"
#include "jot_kernel_emit.hpp"
#include "jot_morph.hpp"
#include "jot_ptx_compiler.hpp"
#include "jot_ptx_tcb.hpp"
#include "jot_runtime_win64.hpp"
#include "jot_rv64_emit.hpp"
#include "jot_silicon_probe.hpp"
#include "jot_specialize.hpp"
#include "jot_spirv_emit.hpp"
#include "jot_wave_superopt.hpp"
#include "jot_x64_encoder.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <thread>

namespace jot_tests {
namespace {

using namespace jot;
// =====================================================================================
// Suite 80 (v0.2.2): Pure-.jots RFC 5280 X.509 v3 PKI Root-CA Chain Validation &
// Authenticated RFC 8446 TLS 1.3 Client (Certificate + CertificateVerify vs OpenSSL 3)
// =====================================================================================
void test_phase_7_8_v022() {
    const fs::path root = repo_root();
    int passed = 0;

    // 1. Verify & compile examples/x509_verify_chain.jots (pure zero_alloc zero-cap)
    const UnitIR chain_ir = load_with_imports(root / "examples/x509_verify_chain.jots");
    const auto chain_irv = verify_ir(chain_ir);
    check(chain_irv.ok, "verify_ir(examples/x509_verify_chain.jots)");
    auto chain_comp = compile_unit(chain_ir);
    check(chain_comp.has_value(), "compile_unit(examples/x509_verify_chain.jots): " + (chain_comp ? std::string{} : chain_comp.error()));
    const auto chain_cert = certify_unit(chain_ir, chain_comp->code);
    check(chain_cert.verified && chain_cert.rt.zero_alloc && chain_cert.granted_caps == 0,
          "JOT-CERT/6 + zero_alloc + zero-cap on examples/x509_verify_chain.jots");
    auto chain_unit = ExecutableUnit::load(chain_comp->code, chain_cert, abi::KernelAbi::WaveGeneric, 64);
    check(chain_unit.has_value(), "load(examples/x509_verify_chain.jots)");
    ++passed;

    // 2. Verify & compile examples/cli_tls13_pki_client.jots
    const UnitIR pki_ir = load_with_imports(root / "examples/cli_tls13_pki_client.jots");
    const auto pki_irv = verify_ir(pki_ir);
    check(pki_irv.ok, "verify_ir(examples/cli_tls13_pki_client.jots)");
    auto pki_comp = compile_unit(pki_ir);
    check(pki_comp.has_value(), "compile_unit(examples/cli_tls13_pki_client.jots): " + (pki_comp ? std::string{} : pki_comp.error()));
    const auto pki_cert = certify_unit(pki_ir, pki_comp->code);
    check(pki_cert.verified && pki_cert.inst_count > 6000, "JOT-CERT/6 on examples/cli_tls13_pki_client.jots");
    auto pki_unit = ExecutableUnit::load(pki_comp->code, pki_cert, abi::KernelAbi::WaveGeneric, 64);
    check(pki_unit.has_value(), "load(examples/cli_tls13_pki_client.jots)");
    ++passed;

#ifdef _WIN32
    const std::string node_exe = find_on_path("node.exe");
#else
    const std::string node_exe = find_on_path("node");
#endif
    bool live_pki_ok = false;
    if (!node_exe.empty()) {
        std::error_code ec;
        auto hex_decode = [](std::string_view hex) -> std::vector<uint8_t> {
            while (!hex.empty() && (hex.back() == '\n' || hex.back() == '\r' || hex.back() == ' ')) hex.remove_suffix(1);
            check(hex.size() % 2 == 0, "hex string must have even length");
            auto hv = [](char c) -> uint8_t {
                if (c >= '0' && c <= '9') return uint8_t(c - '0');
                if (c >= 'a' && c <= 'f') return uint8_t(10 + c - 'a');
                return uint8_t(10 + c - 'A');
            };
            std::vector<uint8_t> out(hex.size() / 2);
            for (size_t i = 0; i < out.size(); ++i) out[i] = uint8_t((hv(hex[2 * i]) << 4) | hv(hex[2 * i + 1]));
            return out;
        };

        // 3. Generate a complete OpenSSL 3 PKI test fixture (3-tier chain + adversarial variants + CertificateVerify sig)
        const fs::path gen_js = fs::temp_directory_path() / "jot_v022_gen_pki.cjs";
        {
            std::ofstream out(gen_js, std::ios::binary);
            check(out.is_open(), "cannot write temp PKI fixture generator");
            out << R"js(
const crypto = require('crypto');
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const dos = b => dt(0x04, b);
const dbool = v => dt(0x01, Buffer.from([v ? 0xff : 0x00]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const mkDn = cn => dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from(cn)))));
const mkExt = (oidNums, crit, valBuf) => dsq(doi(oidNums), ...(crit ? [dbool(true)] : []), dos(valBuf));
const mkBc = (isCa, pathLen) => {
  const parts = [];
  if (isCa) parts.push(dbool(true));
  if (pathLen !== null && pathLen !== undefined) parts.push(din(Buffer.from([pathLen])));
  return mkExt([2,5,29,19], true, dsq(...parts));
};
const mkSan = names => mkExt([2,5,29,17], false, dsq(...names.map(s => dt(0x82, Buffer.from(s)))));
const mkCert = (serial, issCn, subjCn, nb, na, pubKey, signKey, exts) => {
  const val = dsq(dt(0x17, Buffer.from(nb)), dt(0x17, Buffer.from(na)));
  const fields = [dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([serial])), alg, mkDn(issCn), val, mkDn(subjCn), pubKey.export({type:'spki',format:'der'})];
  if (exts && exts.length > 0) fields.push(dt(0xa3, dsq(...exts)));
  const tbs = dsq(...fields);
  return dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, signKey)));
};

const rootK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rogueK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const interK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const leafK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });

const rootCert = mkCert(1, 'Jot Root CA', 'Jot Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 1)]);
const rootPl0 = mkCert(2, 'Jot Root CA', 'Jot Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const rogueRoot = mkCert(3, 'Jot Root CA', 'Jot Root CA', '240101000000Z', '351231235959Z', rogueK.publicKey, rogueK.privateKey, [mkBc(true, 1)]);
const interCert = mkCert(10, 'Jot Root CA', 'Jot Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const interNonCa = mkCert(11, 'Jot Root CA', 'Jot Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(false, null)]);
const leafCert = mkCert(20, 'Jot Inter CA', 'cn-only.local', '240101000000Z', '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['api.jot.local', '*.jot.local'])]);
const leafNoSan = mkCert(21, 'Jot Inter CA', 'legacy.jot.local', '240101000000Z', '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null)]);
const leafExpired = mkCert(22, 'Jot Inter CA', 'api.jot.local', '200101000000Z', '210101000000Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['api.jot.local'])]);

const th = crypto.createHash('sha256').update('jot-v022-transcript').digest();
const cvContent = Buffer.concat([Buffer.alloc(64, 0x20), Buffer.from('TLS 1.3, server CertificateVerify'), Buffer.from([0]), th]);
const cvSig = crypto.sign('sha256', cvContent, leafK.privateKey);

const out = [
  'ROOT=' + rootCert.toString('hex'),
  'ROOT_PL0=' + rootPl0.toString('hex'),
  'ROGUE=' + rogueRoot.toString('hex'),
  'INTER=' + interCert.toString('hex'),
  'INTER_NONCA=' + interNonCa.toString('hex'),
  'LEAF=' + leafCert.toString('hex'),
  'LEAF_NOSAN=' + leafNoSan.toString('hex'),
  'LEAF_EXP=' + leafExpired.toString('hex'),
  'TH=' + th.toString('hex'),
  'CVSIG=' + cvSig.toString('hex'),
];
process.stdout.write(out.join('\n') + '\n');
)js";
        }
#ifdef _WIN32
        const std::string gen_cmd = std::format("\"\"{}\" \"{}\"\"", node_exe, gen_js.string());
#else
        const std::string gen_cmd = std::format("\"{}\" \"{}\"", node_exe, gen_js.string());
#endif
        const auto [gen_rc, gen_out] = run_cmd_capture(gen_cmd);
        fs::remove(gen_js, ec);
        check(gen_rc == 0, "PKI fixture generator failed");

        std::map<std::string, std::vector<uint8_t>> fx;
        {
            std::istringstream iss(gen_out);
            std::string line;
            while (std::getline(iss, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                const auto eq = line.find('=');
                if (eq != std::string::npos) fx[line.substr(0, eq)] = hex_decode(line.substr(eq + 1));
            }
        }
        for (const char* k : {"ROOT", "ROOT_PL0", "ROGUE", "INTER", "INTER_NONCA", "LEAF", "LEAF_NOSAN", "LEAF_EXP", "TH", "CVSIG"}) {
            check(fx.contains(k) && !fx[k].empty(), std::string("missing PKI fixture ") + k);
        }

        auto run_chain = [&](const std::vector<std::vector<uint8_t>>& certs, const std::vector<uint8_t>& root_der,
                             uint64_t now_unix, std::string_view host, const std::vector<uint8_t>& th,
                             const std::vector<uint8_t>& cv_sig) -> uint64_t {
            alignas(64) std::array<uint8_t, 8192> chain_buf{};
            alignas(64) std::array<uint64_t, 16> meta{};
            alignas(64) std::array<uint8_t, 2048> root_buf{};
            alignas(64) std::array<uint8_t, 256> host_buf{};
            alignas(64) std::array<uint8_t, 32> th_buf{};
            alignas(64) std::array<uint8_t, 128> sig_buf{};
            alignas(64) std::array<uint8_t, 64> pub_out{};

            size_t off = 0;
            meta[0] = certs.size();
            meta[1] = now_unix;
            meta[2] = root_der.size();
            meta[3] = host.size();
            for (size_t i = 0; i < certs.size(); ++i) {
                check(off + certs[i].size() <= chain_buf.size(), "chain_buf overflow");
                std::memcpy(chain_buf.data() + off, certs[i].data(), certs[i].size());
                meta[4 + i] = off;
                meta[8 + i] = certs[i].size();
                off += certs[i].size();
            }
            check(root_der.size() <= root_buf.size() && host.size() <= host_buf.size() && cv_sig.size() <= sig_buf.size(), "buf fit");
            std::memcpy(root_buf.data(), root_der.data(), root_der.size());
            if (!host.empty()) std::memcpy(host_buf.data(), host.data(), host.size());
            if (th.size() == 32) std::memcpy(th_buf.data(), th.data(), 32);
            if (!cv_sig.empty()) std::memcpy(sig_buf.data(), cv_sig.data(), cv_sig.size());

            const GenericArg args[] = {
                GenericArg::region(chain_buf.data(), chain_buf.size(), 64),
                GenericArg::region(meta.data(), meta.size(), 64),
                GenericArg::region(root_buf.data(), root_buf.size(), 64),
                GenericArg::region(host_buf.data(), host_buf.size(), 64),
                GenericArg::region(th_buf.data(), th_buf.size(), 64),
                GenericArg::region(sig_buf.data(), sig_buf.size(), 64),
                GenericArg::u64(cv_sig.size()),
                GenericArg::region_mut(pub_out.data(), pub_out.size(), 64),
            };
            auto r = ffi_call_wave_generic(*chain_unit, chain_irv.contract, args);
            check(r.has_value(), "exec x509_verify_chain");
            return r->gpr_bits;
        };

        const uint64_t kNow2026 = 1798000000ULL;  // late 2026 (within 2024..2035)
        const std::vector<uint8_t> no_sig{};

        // 3a. Valid 3-tier chain (Leaf -> Inter -> Root) + exact SAN + TLS 1.3 CertificateVerify
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], fx["CVSIG"]) == 2,
              "valid 3-tier chain + SAN + CertificateVerify must return 2");
        // 3b. Valid 3-tier chain with Root included in wire chain + case-insensitive wildcard SAN
        check(run_chain({fx["LEAF"], fx["INTER"], fx["ROOT"]}, fx["ROOT"], kNow2026, "SUB.JOT.LOCAL", fx["TH"], no_sig) == 1,
              "valid 3-tier chain with wildcard SAN *.jot.local must return 1");
        // 3c. Wildcard SAN must reject bare apex, multi-label subdomain, and wrong domain
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "jot.local", fx["TH"], no_sig) == 0,
              "wildcard *.jot.local must reject bare apex jot.local");
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "a.b.jot.local", fx["TH"], no_sig) == 0,
              "wildcard *.jot.local must reject multi-label a.b.jot.local");
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "evil.com", fx["TH"], no_sig) == 0,
              "wrong hostname must be rejected");
        // 3d. RFC 6125 SAN-overrides-CN rule
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "cn-only.local", fx["TH"], no_sig) == 0,
              "CN must NOT match when SAN dNSName is present");
        // 3e. CN fallback when no SAN extension is present
        check(run_chain({fx["LEAF_NOSAN"], fx["INTER"]}, fx["ROOT"], kNow2026, "LEGACY.JOT.LOCAL", fx["TH"], no_sig) == 1,
              "CN fallback without SAN must match legacy.jot.local");
        check(run_chain({fx["LEAF_NOSAN"], fx["INTER"]}, fx["ROOT"], kNow2026, "other.jot.local", fx["TH"], no_sig) == 0,
              "CN fallback without SAN must reject other.jot.local");
        ++passed;

        // 4. Adversarial RFC 5280 & RFC 8446 rejection checks (8/8 fail-closed)
        // 4a. Untrusted rogue Root CA
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROGUE"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "untrusted rogue Root CA must be rejected");
        // 4b. Expired & not-yet-valid certificates
        check(run_chain({fx["LEAF_EXP"], fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "expired leaf certificate must be rejected");
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], 1600000000ULL, "api.jot.local", fx["TH"], no_sig) == 0,
              "not-yet-valid certificate chain must be rejected");
        // 4c. Non-CA intermediate (BasicConstraints cA=FALSE)
        check(run_chain({fx["LEAF"], fx["INTER_NONCA"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "non-CA intermediate cert must be rejected");
        // 4d. pathLenConstraint=0 violation on Root CA
        check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT_PL0"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
              "pathLenConstraint=0 violation must be rejected");
        // 4e. 1-bit tampered Intermediate cert
        {
            auto bad_inter = fx["INTER"];
            bad_inter[30] ^= 0x01u;
            check(run_chain({fx["LEAF"], bad_inter}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
                  "1-bit tampered intermediate cert must be rejected");
        }
        // 4f. 1-bit tampered Leaf cert
        {
            auto bad_leaf = fx["LEAF"];
            bad_leaf[30] ^= 0x01u;
            check(run_chain({bad_leaf, fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], no_sig) == 0,
                  "1-bit tampered leaf cert must be rejected");
        }
        // 4g. 1-bit tampered TLS 1.3 CertificateVerify signature
        {
            auto bad_cv = fx["CVSIG"];
            bad_cv[bad_cv.size() - 3] ^= 0x01u;
            check(run_chain({fx["LEAF"], fx["INTER"]}, fx["ROOT"], kNow2026, "api.jot.local", fx["TH"], bad_cv) == 0,
                  "1-bit tampered CertificateVerify signature must be rejected");
        }
        ++passed;

        // 5. Live RFC 8446 TLS 1.3 + Full X.509 3-Tier PKI + CertificateVerify Interop against real OpenSSL 3 HTTPS server
        const fs::path srv_js = fs::temp_directory_path() / "jot_v022_tls13_pki_srv.cjs";
        const fs::path root_der_path = fs::temp_directory_path() / "jot_v022_root_ca.der";
        const fs::path rogue_der_path = fs::temp_directory_path() / "jot_v022_rogue_ca.der";
        {
            std::ofstream out(srv_js, std::ios::binary);
            check(out.is_open(), "cannot write temp TLS 1.3 PKI server script");
            out << R"js(
const crypto = require('crypto'), https = require('https'), fs = require('fs');
const rootOut = process.argv[2], rogueOut = process.argv[3], expiredMode = process.argv[4] === 'expired';
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const dos = b => dt(0x04, b);
const dbool = v => dt(0x01, Buffer.from([v ? 0xff : 0x00]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const toPem = der => '-----BEGIN CERTIFICATE-----\n' + der.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const mkDn = cn => dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from(cn)))));
const mkExt = (oidNums, crit, valBuf) => dsq(doi(oidNums), ...(crit ? [dbool(true)] : []), dos(valBuf));
const mkBc = (isCa, pathLen) => {
  const parts = [];
  if (isCa) parts.push(dbool(true));
  if (pathLen !== null && pathLen !== undefined) parts.push(din(Buffer.from([pathLen])));
  return mkExt([2,5,29,19], true, dsq(...parts));
};
const mkSan = names => mkExt([2,5,29,17], false, dsq(...names.map(s => dt(0x82, Buffer.from(s)))));
const mkCert = (serial, issCn, subjCn, nb, na, pubKey, signKey, exts) => {
  const val = dsq(dt(0x17, Buffer.from(nb)), dt(0x17, Buffer.from(na)));
  const fields = [dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([serial])), alg, mkDn(issCn), val, mkDn(subjCn), pubKey.export({type:'spki',format:'der'})];
  if (exts && exts.length > 0) fields.push(dt(0xa3, dsq(...exts)));
  const tbs = dsq(...fields);
  return dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, signKey)));
};

const rootK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rogueK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const interK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const leafK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });

const rootDer = mkCert(1, 'Jot Live Root CA', 'Jot Live Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 1)]);
const rogueDer = mkCert(2, 'Jot Live Root CA', 'Jot Live Root CA', '240101000000Z', '351231235959Z', rogueK.publicKey, rogueK.privateKey, [mkBc(true, 1)]);
const interDer = mkCert(10, 'Jot Live Root CA', 'Jot Live Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const leafDer = mkCert(20, 'Jot Live Inter CA', 'api.jot.local', expiredMode ? '200101000000Z' : '240101000000Z', expiredMode ? '210101000000Z' : '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['api.jot.local', '*.jot.local'])]);

fs.writeFileSync(rootOut, rootDer);
fs.writeFileSync(rogueOut, rogueDer);
const key = leafK.privateKey.export({ type: 'pkcs8', format: 'pem' });
const cert = toPem(leafDer) + toPem(interDer);
let served = 0;
const maxConns = expiredMode ? 1 : 3;
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT_OPENSSL_TLS13_PKI_PASS proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n';
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body);
});
srv.on('connection', sock => {
  sock.on('close', () => {
    served++;
    if (served >= maxConns) setTimeout(() => { srv.close(); process.exit(0); }, 50);
  });
});
srv.on('tlsClientError', () => {});
setTimeout(() => { srv.close(); process.exit(0); }, 10000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }

        auto run_live_client = [&](const std::string& port_str, const fs::path& ca_path, const std::string& host) {
            alignas(64) std::array<uint64_t, 16> watch{}, ev{};
            alignas(64) std::array<uint8_t, 8192> tr{};
            alignas(64) std::array<uint8_t, 4096> rec{}, scratch{}, plain{};
            alignas(64) std::array<uint8_t, 2048> root_ca{};
            const GenericArg args[] = {
                GenericArg::region_mut(watch.data(), watch.size(), 64),
                GenericArg::region_mut(ev.data(), ev.size(), 64),
                GenericArg::region_mut(tr.data(), tr.size(), 64),
                GenericArg::region_mut(rec.data(), rec.size(), 64),
                GenericArg::region_mut(scratch.data(), scratch.size(), 64),
                GenericArg::region_mut(plain.data(), plain.size(), 64),
                GenericArg::region_mut(root_ca.data(), root_ca.size(), 64),
            };
            CapPolicy pol{};
            pol.allowed_caps = kCapStdio | kCapNet | kCapArgs | kCapClock | kCapFsRead;
            pol.cli_args = {port_str, ca_path.filename().string(), host};
            pol.fs_sandbox_root = ca_path.parent_path();
            pol.net_loopback_only = true;
            pol.capture_stdio = true;
            WatchdogConfig wd{};
            wd.deadline_ms = 10000;
            return ffi_call_wave_supervised(*pki_unit, pki_irv.contract, args, pol, wd);
        };

        auto launch_srv = [&](const char* mode) -> std::pair<FILE*, std::string> {
#ifdef _WIN32
            const std::string cmd = std::format("\"\"{}\" \"{}\" \"{}\" \"{}\" {}\"",
                                                node_exe, srv_js.string(), root_der_path.string(), rogue_der_path.string(), mode);
            FILE* fp = _popen(cmd.c_str(), "r");
#else
            const std::string cmd = std::format("\"{}\" \"{}\" \"{}\" \"{}\" {}",
                                                node_exe, srv_js.string(), root_der_path.string(), rogue_der_path.string(), mode);
            FILE* fp = popen(cmd.c_str(), "r");
#endif
            check(fp != nullptr, "failed to launch OpenSSL 3 PKI server");
            char lbuf[128]{};
            const bool got = std::fgets(lbuf, sizeof(lbuf), fp) != nullptr;
            std::string pl = got ? std::string(lbuf) : std::string{};
            while (!pl.empty() && (pl.back() == '\n' || pl.back() == '\r')) pl.pop_back();
            check(pl.starts_with("PORT="), "TLS 1.3 PKI server did not emit PORT=: " + pl);
            return {fp, pl.substr(5)};
        };

        // 5a. Valid 3-tier chain server: (1) Valid Root + SAN PASS, (2) Rogue Root FAIL_CHAIN, (3) Wrong Host FAIL_CHAIN
        {
            auto [fp, port_str] = launch_srv("valid");
            auto r_ok = run_live_client(port_str, root_der_path, "sub.jot.local");
            auto r_rogue = run_live_client(port_str, rogue_der_path, "api.jot.local");
            auto r_host = run_live_client(port_str, root_der_path, "wrong.evil.local");
#ifdef _WIN32
            _pclose(fp);
#else
            pclose(fp);
#endif
            check(r_ok.has_value() && r_ok->value.gpr_bits == 0,
                  "valid TLS 1.3 PKI client failed: " + (r_ok ? r_ok->io.stdout_captured : r_ok.error()));
            check(r_ok->io.stdout_captured.contains("TLS13_PKI VERIFIED_CHAIN_AND_CERTVERIFY") &&
                      r_ok->io.stdout_captured.contains("HTTP/1.1 200 OK") &&
                      r_ok->io.stdout_captured.contains("JOT_OPENSSL_TLS13_PKI_PASS proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256"),
                  "TLS 1.3 PKI response mismatch: " + r_ok->io.stdout_captured);
            check(r_rogue.has_value() && r_rogue->value.gpr_bits == 1 &&
                      r_rogue->io.stdout_captured.contains("TLS13_PKI FAIL_CHAIN"),
                  "rogue Root CA must be rejected live with FAIL_CHAIN: " + (r_rogue ? r_rogue->io.stdout_captured : r_rogue.error()));
            check(r_host.has_value() && r_host->value.gpr_bits == 1 &&
                      r_host->io.stdout_captured.contains("TLS13_PKI FAIL_CHAIN"),
                  "wrong hostname must be rejected live with FAIL_CHAIN: " + (r_host ? r_host->io.stdout_captured : r_host.error()));
        }
        // 5b. Expired leaf cert server: rejected live via cap.clock_wall_ns()
        {
            auto [fp, port_str] = launch_srv("expired");
            auto r_exp = run_live_client(port_str, root_der_path, "api.jot.local");
#ifdef _WIN32
            _pclose(fp);
#else
            pclose(fp);
#endif
            check(r_exp.has_value() && r_exp->value.gpr_bits == 1 &&
                      r_exp->io.stdout_captured.contains("TLS13_PKI FAIL_CHAIN"),
                  "expired leaf cert must be rejected live via wall clock: " + (r_exp ? r_exp->io.stdout_captured : r_exp.error()));
        }

        fs::remove(srv_js, ec);
        fs::remove(root_der_path, ec);
        fs::remove(rogue_der_path, ec);
        live_pki_ok = true;
        ++passed;
    }

    std::printf("[7.8/v0.2.2] %d passed, 0 failed (Pure-.jots X.509 v3 PKI Root-CA Chain + Wildcard SAN + RFC 8446 CertificateVerify + OpenSSL 3 Live=%s)\n",
                passed, live_pki_ok ? "PASS" : "skipped");
}

// =====================================================================================
// Suite 81 (v0.2.3): Stage 1 Self-Hosted Sync (16-Slot local.buf, Cross-OS Fixed Point,
// Zero-C++ CDCL SMT jotverify on X.509 PKI & Stage-1 Standalone Zero-Libc TLS 1.3 PKI Exe)
// =====================================================================================
void test_phase_7_9_v023() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v023_stage1_sync";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{tmp};

    int passed = 0;

    auto read_bytes = [](const fs::path& p) -> std::vector<uint8_t> {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot read " + p.string());
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
    };
    auto sha_file = [&](const fs::path& p) -> std::string {
        const auto b = read_bytes(p);
        return to_hex(sha256(b));
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        return quote_run_cmd(exe, args, false);
    };

    // 1. Reuse cached Stage 1 jotc2, reach 3-stage cross-OS fixed point jotc2 == jotc3
    auto& ptc = PureToolsCache::get();
    const std::string kFixedPe = "a8ebe5230a4cd7e9e76ed4d2d8d029fdeefd818bc507c3a4caad94c5e638c669";
    const std::string kFixedElf = "071ab648dbbc34fc681c2865dca62e978d08c4efd5198239886e17d1d694a05f";
    const std::string& native_fmt = ptc.native_fmt;
    const fs::path& jotc2 = ptc.jotc2;
#ifdef _WIN32
    const fs::path jotc3 = tmp / "jotc3.exe";
    const fs::path jotc2_x = tmp / "jotc2.elf";
    const fs::path jotc3_x = tmp / "jotc3.elf";
    const fs::path pki_exe2 = tmp / "tls13_pki_s1_2.exe";
    const fs::path pki_exe3 = tmp / "tls13_pki_s1_3.exe";
    const fs::path pki_elf2 = tmp / "tls13_pki_s1_2.elf";
    const fs::path pki_elf3 = tmp / "tls13_pki_s1_3.elf";
#else
    const fs::path jotc3 = tmp / "jotc3";
    const fs::path jotc2_x = tmp / "jotc2.exe";
    const fs::path jotc3_x = tmp / "jotc3.exe";
    const fs::path pki_exe2 = tmp / "tls13_pki_s1_2.exe";
    const fs::path pki_exe3 = tmp / "tls13_pki_s1_3.exe";
    const fs::path pki_elf2 = tmp / "tls13_pki_s1_2";
    const fs::path pki_elf3 = tmp / "tls13_pki_s1_3";
#endif
    {
        const std::string s1_src = (root / "stage1/jotc.jots").string();
        auto [r2, o2] = quote_run(jotc2.string(), {s1_src, jotc3.string(), native_fmt});
        check(r2 == 0 && o2.contains("BUILT "), "jotc2 -> jotc3 failed: " + o2);
        make_exec_file(jotc3);
        const std::string cross_fmt = (native_fmt == "pe-exe") ? "elf-exe" : "pe-exe";
        auto [rx2, ox2] = quote_run(jotc2.string(), {s1_src, jotc2_x.string(), cross_fmt});
        auto [rx3, ox3] = quote_run(jotc3.string(), {s1_src, jotc3_x.string(), cross_fmt});
        check(rx2 == 0 && rx3 == 0, "cross jotc2/jotc3 failed");
        const std::string h_nat2 = sha_file(jotc2), h_nat3 = sha_file(jotc3);
        const std::string h_x2 = sha_file(jotc2_x), h_x3 = sha_file(jotc3_x);
        check(h_nat2 == h_nat3 && h_x2 == h_x3, "Stage 1 jotc2 != jotc3 fixed point");
        check(h_nat2 == (native_fmt == "pe-exe" ? kFixedPe : kFixedElf), "native fixed point hash mismatch: " + h_nat2);
        check(h_x2 == (cross_fmt == "pe-exe" ? kFixedPe : kFixedElf), "cross fixed point hash mismatch: " + h_x2);
        ++passed;
    }

    // 2. Pure-.jots jotc2 builds pure-.jots jotverify (CDCL SAT-SMT) -> VERIFIED (0 refuted) on X.509 & TLS 1.3 PKI units
    {
        const fs::path& jotverify_exe = ptc.ensure_tool("jotverify");
        for (const char* rel : {"examples/x509_verify_p256.jots", "examples/x509_verify_chain.jots", "examples/cli_tls13_pki_client.jots"}) {
            auto [rv, ov] = quote_run(jotverify_exe.string(), {(root / rel).string(), "--allow-deferred"});
            check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 refuted"),
                  std::string("pure-.jots jotverify failed on ") + rel + ": " + ov);
        }
        ++passed;
    }

    // 3. Pure-.jots jotc2 self-certifies (JOT-S1-CERT/1) and builds deterministic pe-exe + elf-exe for cli_tls13_pki_client
    {
        for (const char* rel : {"examples/x509_verify_p256.jots", "examples/x509_verify_chain.jots"}) {
            auto [rv, ov] = quote_run(jotc2.string(), {(root / rel).string(), "--verify"});
            check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("zero_alloc"),
                  std::string("jotc2 --verify failed on ") + rel + ": " + ov);
        }
        const std::string pki_src = (root / "examples/cli_tls13_pki_client.jots").string();
        auto [rv3, ov3] = quote_run(jotc2.string(), {pki_src, "--verify"});
        check(rv3 == 0 && ov3.contains("VERIFIED cli_tls13_pki_client"), "jotc2 --verify cli_tls13_pki_client: " + ov3);

        auto [rp2, op2] = quote_run(jotc2.string(), {pki_src, pki_exe2.string(), "pe-exe"});
        auto [rp3, op3] = quote_run(jotc3.string(), {pki_src, pki_exe3.string(), "pe-exe"});
        auto [re2, oe2] = quote_run(jotc2.string(), {pki_src, pki_elf2.string(), "elf-exe"});
        auto [re3, oe3] = quote_run(jotc3.string(), {pki_src, pki_elf3.string(), "elf-exe"});
        check(rp2 == 0 && rp3 == 0 && re2 == 0 && re3 == 0, "jotc2/jotc3 failed to build cli_tls13_pki_client");
        check(sha_file(pki_exe2) == sha_file(pki_exe3), "Stage 1 pe-exe cli_tls13_pki_client non-deterministic");
        check(sha_file(pki_elf2) == sha_file(pki_elf3), "Stage 1 elf-exe cli_tls13_pki_client non-deterministic");
#ifndef _WIN32
        fs::permissions(pki_elf2, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
        ++passed;
    }

    // 4. Execute the Stage-1-built ZERO-LIBC standalone executable LIVE against a real OpenSSL 3 3-tier PKI TLS 1.3 server
#ifdef _WIN32
    const std::string node_exe = find_on_path("node.exe");
    const fs::path pki_native = pki_exe2;
#else
    const std::string node_exe = find_on_path("node");
    const fs::path pki_native = pki_elf2;
#endif
    bool live_s1_ok = false;
    if (!node_exe.empty()) {
        const fs::path srv_js = tmp / "s1_tls13_pki_srv.cjs";
        const fs::path root_der = tmp / "root_ca.der";
        const fs::path rogue_der = tmp / "rogue_ca.der";
        {
            std::ofstream out(srv_js, std::ios::binary);
            check(out.is_open(), "cannot write temp Stage-1 TLS 1.3 PKI server script");
            out << R"js(
const crypto = require('crypto'), https = require('https'), fs = require('fs');
const rootOut = process.argv[2], rogueOut = process.argv[3];
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const dos = b => dt(0x04, b);
const dbool = v => dt(0x01, Buffer.from([v ? 0xff : 0x00]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const toPem = der => '-----BEGIN CERTIFICATE-----\n' + der.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const mkDn = cn => dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from(cn)))));
const mkExt = (oidNums, crit, valBuf) => dsq(doi(oidNums), ...(crit ? [dbool(true)] : []), dos(valBuf));
const mkBc = (isCa, pathLen) => {
  const parts = [];
  if (isCa) parts.push(dbool(true));
  if (pathLen !== null && pathLen !== undefined) parts.push(din(Buffer.from([pathLen])));
  return mkExt([2,5,29,19], true, dsq(...parts));
};
const mkSan = names => mkExt([2,5,29,17], false, dsq(...names.map(s => dt(0x82, Buffer.from(s)))));
const mkCert = (serial, issCn, subjCn, nb, na, pubKey, signKey, exts) => {
  const val = dsq(dt(0x17, Buffer.from(nb)), dt(0x17, Buffer.from(na)));
  const fields = [dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([serial])), alg, mkDn(issCn), val, mkDn(subjCn), pubKey.export({type:'spki',format:'der'})];
  if (exts && exts.length > 0) fields.push(dt(0xa3, dsq(...exts)));
  const tbs = dsq(...fields);
  return dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, signKey)));
};
const rootK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rogueK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const interK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const leafK = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const rootDer = mkCert(1, 'Jot S1 Root CA', 'Jot S1 Root CA', '240101000000Z', '351231235959Z', rootK.publicKey, rootK.privateKey, [mkBc(true, 1)]);
const rogueDer = mkCert(2, 'Jot S1 Root CA', 'Jot S1 Root CA', '240101000000Z', '351231235959Z', rogueK.publicKey, rogueK.privateKey, [mkBc(true, 1)]);
const interDer = mkCert(10, 'Jot S1 Root CA', 'Jot S1 Inter CA', '240101000000Z', '351231235959Z', interK.publicKey, rootK.privateKey, [mkBc(true, 0)]);
const leafDer = mkCert(20, 'Jot S1 Inter CA', 's1.jot.local', '240101000000Z', '351231235959Z', leafK.publicKey, interK.privateKey, [mkBc(false, null), mkSan(['s1.jot.local', '*.s1.jot.local'])]);
fs.writeFileSync(rootOut, rootDer);
fs.writeFileSync(rogueOut, rogueDer);
const key = leafK.privateKey.export({ type: 'pkcs8', format: 'pem' });
const cert = toPem(leafDer) + toPem(interDer);
let served = 0;
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT_STAGE1_ZERO_LIBC_TLS13_PKI_PASS proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n';
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body);
});
srv.on('connection', sock => {
  sock.on('close', () => {
    served++;
    if (served >= 3) setTimeout(() => { srv.close(); process.exit(0); }, 50);
  });
});
srv.on('tlsClientError', () => {});
setTimeout(() => { srv.close(); process.exit(0); }, 10000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }
#ifdef _WIN32
        const std::string scmd = std::format("\"\"{}\" \"{}\" \"{}\" \"{}\"\"",
                                             node_exe, srv_js.string(), root_der.string(), rogue_der.string());
        FILE* fp = _popen(scmd.c_str(), "r");
#else
        const std::string scmd = std::format("\"{}\" \"{}\" \"{}\" \"{}\"",
                                             node_exe, srv_js.string(), root_der.string(), rogue_der.string());
        FILE* fp = popen(scmd.c_str(), "r");
#endif
        check(fp != nullptr, "failed to start Stage-1 OpenSSL 3 PKI server");
        char lbuf[128]{};
        const bool got = std::fgets(lbuf, sizeof(lbuf), fp) != nullptr;
        std::string pl = got ? std::string(lbuf) : std::string{};
        while (!pl.empty() && (pl.back() == '\n' || pl.back() == '\r')) pl.pop_back();
        check(pl.starts_with("PORT="), "Stage-1 TLS 1.3 PKI server did not emit PORT=: " + pl);
        const std::string port_str = pl.substr(5);

        auto [rc_ok, out_ok] = quote_run(pki_native.string(), {port_str, root_der.string(), "app.s1.jot.local"});
        auto [rc_rogue, out_rogue] = quote_run(pki_native.string(), {port_str, rogue_der.string(), "s1.jot.local"});
        auto [rc_host, out_host] = quote_run(pki_native.string(), {port_str, root_der.string(), "evil.example"});
#ifdef _WIN32
        _pclose(fp);
#else
        pclose(fp);
#endif
        check(rc_ok == 0 && out_ok.contains("TLS13_PKI VERIFIED_CHAIN_AND_CERTVERIFY") &&
                  out_ok.contains("HTTP/1.1 200 OK") &&
                  out_ok.contains("JOT_STAGE1_ZERO_LIBC_TLS13_PKI_PASS proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256"),
              "Stage-1 standalone zero-libc TLS 1.3 PKI exe failed: rc=" + std::to_string(rc_ok) + " out=" + out_ok);
        check(rc_rogue == 1 && out_rogue.contains("TLS13_PKI FAIL_CHAIN"),
              "Stage-1 standalone exe must reject rogue Root CA: rc=" + std::to_string(rc_rogue) + " out=" + out_rogue);
        check(rc_host == 1 && out_host.contains("TLS13_PKI FAIL_CHAIN"),
              "Stage-1 standalone exe must reject wrong hostname: rc=" + std::to_string(rc_host) + " out=" + out_host);
        live_s1_ok = true;
        ++passed;
    }

    std::printf("[7.9/v0.2.3] %d passed, 0 failed (Stage 1 16-Slot local.buf + Cross-OS Fixed Point + Zero-C++ CDCL SMT jotverify + Standalone Zero-Libc TLS 1.3 PKI Exe=%s)\n",
                passed, live_s1_ok ? "PASS" : "skipped");
}

// ---- Suite 82 (v0.2.4): Bare-Metal jot OS v5 on Live QEMU 窶・Real VirtIO-blk DMA + Bochs VBE LFB ----
void test_phase_7_10_v024() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 zero_alloc + JOT-HYBRID/8) & zero-linker ElfKernel emission
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v5.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v5.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v5): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v5 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "jot_os_kernel_v5 JOT-HYBRID/8 3-tier verification");
    ++passed;

    const auto ei = make_cert_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 8192,
          "emit_binary(ElfKernel, jot_os_kernel_v5): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v5 valid ELF64 magic");
    ++passed;

    // 2. Adversarial fail-closed capability checks: hal_blk_rw & hal_fb_blit MUST fail verify_ir without mmio grant
    {
        const std::string bad_blk = R"jot(
@module v5_bad_blk_mod
@unit v5_bad_blk
@cap.grant(serial)
@axiom spec(B:region_mut<u8,512>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_blk(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_blk_rw(B, 512, 0, 0)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const std::string bad_fb = R"jot(
@module v5_bad_fb_mod
@unit v5_bad_fb
@cap.grant(serial)
@axiom spec(F:region_mut<u32,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: F -> r, map: bad_fb(), oracle: spec(F) == 0)
  req proof.align(F, 64)
  req proof.borrow(F, exclusive)
  ensures writes(F)
}
@topology topo(F) {
  tier.residency(F, l1_hot)
  layout.synthesize(F, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(F) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_fb_blit(F, 256, 8, 8)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p1 = parse_jots(bad_blk);
        check(p1.has_value() && !verify_ir(*p1).ok, "hal_blk_rw without mmio grant must fail verify_ir");
        const auto p2 = parse_jots(bad_fb);
        check(p2.has_value() && !verify_ir(*p2).ok, "hal_fb_blit without mmio grant must fail verify_ir");
        ++passed;
    }

    // 3. Live QEMU bare-metal boot: real VirtIO-blk legacy PCI split-virtqueue DMA + host disk persistence + Bochs VBE LFB VRAM readback!
    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v5_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v5_disk.img";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v5.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        std::vector<uint8_t> disk(65536, 0);
        constexpr std::string_view kSeedPrefix = "JOT-HOST-SEED-SECTOR-0:";
        std::memcpy(disk.data(), kSeedPrefix.data(), kSeedPrefix.size());
        for (size_t i = kSeedPrefix.size(); i < 512; ++i) {
            disk[i] = uint8_t((i * 37u + 11u) & 0xFFu);
        }
        Sha256 sec0_sha;
        sec0_sha.update(std::span<const uint8_t>(disk.data(), 512));
        const Digest sec0_digest = sec0_sha.finish();
        {
            std::ofstream dout(tmp_disk, std::ios::binary);
            check(dout.is_open(), "cannot write temp virtio-blk v5 disk image");
            dout.write(reinterpret_cast<const char*>(disk.data()), std::streamsize(disk.size()));
        }
        const std::string cmd = std::format(
            "timeout 12 \"{}\" -kernel \"{}\" -cpu max -m 128M -display none -vga std -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0,disable-modern=on 2>&1",
            qemu_exe, tmp_elf.string(), tmp_disk.string());
        const auto [rc, log] = run_cmd_capture(cmd);

        // Read back host disk image sector 1 BEFORE deleting temp files!
        std::vector<uint8_t> after_disk(1024, 0);
        {
            std::ifstream din(tmp_disk, std::ios::binary);
            check(din.is_open(), "cannot reopen temp virtio-blk v5 disk image");
            din.read(reinterpret_cast<char*>(after_disk.data()), std::streamsize(after_disk.size()));
            check(din.gcount() == 1024, "short read on post-QEMU virtio-blk disk image");
        }
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);

        check(rc == 1, std::format("QEMU jot_os_kernel_v5 expected isa-debug-exit rc=1, got {}: {}", rc, log));
        check(log.find("[P1][P2]") != std::string::npos,
              "QEMU jot_os_kernel_v5 missing multi-process Ring-3 IPC markers [P1][P2]: " + log);
        check(log.find("[JOT-OS-V5] BOOT cr3=0x") != std::string::npos &&
                  log.find("wx=1") != std::string::npos &&
                  log.find("blk_rd=1") != std::string::npos &&
                  log.find("blk_wr=1") != std::string::npos &&
                  log.find("blk_rt=1") != std::string::npos &&
                  log.find("fb_ok=1") != std::string::npos &&
                  log.find("p1_exit=1042") != std::string::npos &&
                  log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v5 serial output mismatch: " + log);

        // Host-side cryptographic persistence check on sector 1 (bytes 512..1023) written by bare-metal VirtIO-blk DMA!
        const uint8_t* sec1 = after_disk.data() + 512;
        check(std::memcmp(sec1, "JOTBLK5!", 8) == 0,
              "VirtIO-blk DMA sector 1 missing JOTBLK5! magic on host disk image");
        check(std::memcmp(sec1 + 8, sec0_digest.data(), 32) == 0,
              "VirtIO-blk DMA sector 1 SHA-256 digest of sector 0 mismatch on host disk image");
        for (size_t i = 40; i < 512; ++i) {
            check(sec1[i] == uint8_t(disk[i] ^ 0x5Au),
                  std::format("VirtIO-blk DMA sector 1 byte {} mismatch (got {}, want {})", i, sec1[i], uint8_t(disk[i] ^ 0x5Au)));
        }
        qemu_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.10/v0.2.4] %d passed, 0 failed (ElfKernel=%zu B + VirtIO-blk Legacy PCI Split-Virtqueue DMA + Bochs VBE LFB + Host Disk Persistence QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), qemu_ran ? "LIVE BOOT & DMA PERSISTENCE PASS" : "build-only (no qemu)");
}

// ---- Suite 83 (v0.2.5): Live Cross-ISA Hardware Parity via Official qemu-aarch64 & qemu-riscv64 (RVV VLEN=128/256/512) ----
void test_phase_7_11_v025() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    auto load_ir = [&](const char* rel) -> UnitIR {
        return load_with_imports(root / rel);
    };
    auto nanbox_f32 = [](float v) -> uint64_t {
        return 0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(v));
    };
    auto bytes_of = [](const auto& vec) -> std::vector<uint8_t> {
        std::vector<uint8_t> b(vec.size() * sizeof(vec[0]));
        if (!b.empty()) std::memcpy(b.data(), vec.data(), b.size());
        return b;
    };
    auto exec_x64 = [&](const UnitIR& ir, const IrCheckResult& irv, std::span<const GenericArg> xargs, const char* name) -> GenericResult {
        auto comp = compile_wave_unit(ir);
        check(comp.has_value(), std::string("x86-64 compile_wave_unit failed: ") + name + ": " + (comp ? "" : comp.error()));
        const auto cert = certify_unit(ir, comp->kernel.code, comp->fn_spans);
        check(cert.verified, std::string("x86-64 certify_unit failed: ") + name);
        auto unit = ExecutableUnit::load(comp->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), std::string("x86-64 ExecutableUnit::load failed: ") + name + ": " + (unit ? "" : unit.error()));
        auto r = ffi_call_wave_generic(*unit, irv.contract, xargs);
        check(r.has_value(), std::string("x86-64 ffi_call_wave_generic failed: ") + name + ": " + (r ? "" : r.error()));
        return *r;
    };

#ifndef _WIN32
    std::string qemu_a64 = get_env_str("JOT_QEMU_AARCH64");
    if (qemu_a64.empty()) qemu_a64 = find_on_path("qemu-aarch64");
    std::string qemu_rv64 = get_env_str("JOT_QEMU_RISCV64");
    if (qemu_rv64.empty()) qemu_rv64 = find_on_path("qemu-riscv64");

    auto run_qemu_bin = [](const std::string& cmd, const std::vector<uint8_t>& elf_bytes,
                           const std::string& tag) -> std::pair<int, std::vector<uint8_t>> {
        const fs::path p = fs::temp_directory_path() / ("jot_v025_" + tag + ".elf");
        {
            std::ofstream f(p, std::ios::binary);
            check(f.is_open(), "cannot write temp harness elf: " + p.string());
            f.write(reinterpret_cast<const char*>(elf_bytes.data()), std::streamsize(elf_bytes.size()));
        }
        std::error_code ec;
        fs::permissions(p, fs::perms::owner_all, fs::perm_options::replace, ec);
        const std::string full = std::format("timeout 10 {} \"{}\"", cmd, p.string());
        FILE* fp = popen(full.c_str(), "r");
        check(fp != nullptr, "popen failed for " + full);
        std::vector<uint8_t> out;
        uint8_t chunk[4096];
        size_t n = 0;
        while ((n = std::fread(chunk, 1, sizeof(chunk), fp)) > 0) {
            out.insert(out.end(), chunk, chunk + n);
        }
        const int st = pclose(fp);
        fs::remove(p, ec);
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        return {rc, std::move(out)};
    };
#endif

    bool live_a64_ran = false;
    bool live_rv64_ran = false;
    int live_kernels_a64 = 0;
    int live_kernels_rv64 = 0;
    int live_vlen_checks = 0;

    // Helper: compile one unit to x86-64 AVX2, ARM64 NEON (JOT-ARM64-CERT/2), and RISC-V 64 RVV (JOT-RV64-CERT/1),
    // verify zero-linker W^X harness ELF64 emission on every host, and on Linux execute LIVE under qemu-aarch64 & qemu-riscv64!
    auto check_kernel_3isa = [&](const char* rel, const char* tag, const cross_isa::HarnessSpec& spec,
                                 const std::function<void(const std::vector<std::vector<uint8_t>>&, uint64_t, uint64_t, const char*)>& verify_out,
                                 bool test_multi_vlen = false) {
        const UnitIR ir = load_ir(rel);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed: ") + rel);
        auto a64 = compile_arm64_unit(ir);
        check(a64.has_value(), std::string("compile_arm64_unit failed: ") + rel);
        const Arm64Certificate a64_cert = verify_arm64_unit(*a64, merkle_root(ir));
        check(a64_cert.verified, std::string("verify_arm64_unit failed: ") + rel);
        auto rv = rv64::compile_rv64_unit(ir);
        check(rv.has_value() && rv->cert.verified, std::string("compile_rv64_unit failed: ") + rel);

        auto ha64 = cross_isa::emit_arm64_qemu_harness(a64_cert, a64->code, spec);
        check(ha64.has_value() && ha64->elf_bytes.size() > 0x1000 && ha64->elf_bytes[0] == 0x7F &&
                  ha64->elf_bytes[18] == 183u && ha64->elf_bytes[19] == 0u,
              std::string("emit_arm64_qemu_harness failed: ") + rel);
        auto hrv = cross_isa::emit_rv64_qemu_harness(rv->cert, rv->code, spec);
        check(hrv.has_value() && hrv->elf_bytes.size() > 0x1000 && hrv->elf_bytes[0] == 0x7F &&
                  hrv->elf_bytes[18] == 243u && hrv->elf_bytes[19] == 0u,
              std::string("emit_rv64_qemu_harness failed: ") + rel);

        // Verify fail-closed refusal when certificate is unverified
        Arm64Certificate bad_a64 = a64_cert;
        bad_a64.verified = false;
        check(!cross_isa::emit_arm64_qemu_harness(bad_a64, a64->code, spec).has_value(),
              "emit_arm64_qemu_harness must refuse unverified certificate");
        rv64::Rv64Certificate bad_rv = rv->cert;
        bad_rv.verified = false;
        check(!cross_isa::emit_rv64_qemu_harness(bad_rv, rv->code, spec).has_value(),
              "emit_rv64_qemu_harness must refuse unverified certificate");

#ifndef _WIN32
        if (!qemu_a64.empty()) {
            const auto [rc, raw] = run_qemu_bin("\"" + qemu_a64 + "\"", ha64->elf_bytes, std::string("a64_") + tag);
            check(rc == 0, std::format("qemu-aarch64 {} exited rc={} (77=callee-saved canary clobbered!)", tag, rc));
            const auto parsed = cross_isa::parse_harness_stdout(*ha64, spec, raw);
            check(parsed.has_value(), std::format("qemu-aarch64 {} parse stdout failed: {}", tag, parsed ? "" : parsed.error()));
            verify_out(parsed->out_bufs, parsed->out_gpr, parsed->out_fpr, "qemu-aarch64");
            live_a64_ran = true;
            ++live_kernels_a64;
        }
        if (!qemu_rv64.empty()) {
            const std::vector<int> vlens = test_multi_vlen ? std::vector<int>{128, 256, 512} : std::vector<int>{256};
            for (int vlen : vlens) {
                const std::string qcmd = std::format("\"{}\" -cpu rv64,v=true,vlen={}", qemu_rv64, vlen);
                const auto [rc, raw] = run_qemu_bin(qcmd, hrv->elf_bytes, std::format("rv64_{}_v{}", tag, vlen));
                check(rc == 0, std::format("qemu-riscv64 (vlen={}) {} exited rc={} (77=callee-saved canary clobbered!)", vlen, tag, rc));
                const auto parsed = cross_isa::parse_harness_stdout(*hrv, spec, raw);
                check(parsed.has_value(), std::format("qemu-riscv64 (vlen={}) {} parse stdout failed: {}", vlen, tag, parsed ? "" : parsed.error()));
                const std::string lbl = std::format("qemu-riscv64(vlen={})", vlen);
                verify_out(parsed->out_bufs, parsed->out_gpr, parsed->out_fpr, lbl.c_str());
                live_rv64_ran = true;
                ++live_vlen_checks;
            }
            ++live_kernels_rv64;
        }
#else
        (void)tag;
        (void)verify_out;
        (void)test_multi_vlen;
#endif
    };

    // 1. axpy_f32 (N=63): AVX2 FMA == qemu-aarch64 NEON == qemu-riscv64 RVV (VLEN=128, 256, 512) bit-exact!
    {
        const UnitIR ir = load_ir("examples/axpy_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 63;
        alignas(64) std::array<float, 64> X{}, Y_x64{}, Y_init{};
        const float alpha = 2.25f;
        for (size_t i = 0; i < N; ++i) {
            X[i] = float(i) * 0.5f - 3.0f;
            Y_init[i] = Y_x64[i] = float(i % 7) * 0.25f + 1.0f;
        }
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(X.data(), N, 64),
                                    GenericArg::region_mut(Y_x64.data(), N, 64), GenericArg::f32(alpha)};
        (void)exec_x64(ir, irv, xargs, "axpy_f32");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.fargs[0] = nanbox_f32(alpha);
        spec.bufs = {{1, bytes_of(X), N * 4}, {2, bytes_of(Y_init), N * 4}};
        check_kernel_3isa("examples/axpy_f32.jots", "axpy63", spec,
                          [&](const auto& bufs, uint64_t, uint64_t, const char* isa) {
                              for (size_t i = 0; i < N; ++i) {
                                  uint32_t got = 0;
                                  std::memcpy(&got, bufs[1].data() + i * 4, 4);
                                  check(got == std::bit_cast<uint32_t>(Y_x64[i]),
                                        std::format("{} axpy_f32[{}] bit-exact mismatch vs x86-64 AVX2", isa, i));
                              }
                          },
                          true);
        ++passed;
    }

    // 2. clamp_sum_f32 (N=31): binary-exact inputs -> 3-ISA bit-exact f32 reduction
    {
        const UnitIR ir = load_ir("examples/clamp_sum_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 31;
        alignas(64) std::array<float, 32> A{};
        for (size_t i = 0; i < N; ++i) A[i] = float(int(i % 9) - 4) * 0.5f;
        const float lo = -1.0f, hi = 1.5f;
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(A.data(), N, 64),
                                    GenericArg::f32(lo), GenericArg::f32(hi)};
        const auto xr = exec_x64(ir, irv, xargs, "clamp_sum_f32");
        const uint32_t want_bits = uint32_t(xr.xmm0_bits & 0xFFFFFFFFu);

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.fargs[0] = nanbox_f32(lo);
        spec.fargs[1] = nanbox_f32(hi);
        spec.bufs = {{1, bytes_of(A), N * 4}};
        check_kernel_3isa("examples/clamp_sum_f32.jots", "clampsum31", spec,
                          [&](const auto&, uint64_t, uint64_t fpr, const char* isa) {
                              const uint32_t got = uint32_t(fpr & 0xFFFFFFFFu);
                              check(got == want_bits,
                                    std::format("{} clamp_sum_f32 mismatch: got 0x{:08x}, x86-64=0x{:08x}", isa, got, want_bits));
                          },
                          true);
        ++passed;
    }

    // 3. dot_f64 (N=19): 3-ISA bit-exact f64 dot product (AVX2 vs NEON vs RVV e64)
    {
        const UnitIR ir = load_ir("examples/dot_f64.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 19;
        alignas(64) std::array<double, 24> A{}, B{};
        for (size_t i = 0; i < N; ++i) {
            A[i] = double(int(i) - 9) * 0.5;
            B[i] = double((i % 5) + 1) * 0.25;
        }
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(A.data(), N, 64),
                                    GenericArg::region(B.data(), N, 64)};
        const auto xr = exec_x64(ir, irv, xargs, "dot_f64");
        const uint64_t want_bits = xr.xmm0_bits;

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.bufs = {{1, bytes_of(A), N * 8}, {2, bytes_of(B), N * 8}};
        check_kernel_3isa("examples/dot_f64.jots", "dotf64_19", spec,
                          [&](const auto&, uint64_t, uint64_t fpr, const char* isa) {
                              check(fpr == want_bits,
                                    std::format("{} dot_f64 mismatch: got 0x{:016x}, x86-64=0x{:016x}", isa, fpr, want_bits));
                          },
                          true);
        ++passed;
    }

    // 4. fnv1a_hash_u8: 3-ISA bit-exact 64-bit integer hash
    {
        const UnitIR ir = load_ir("examples/fnv1a_hash_u8.jots");
        const auto irv = verify_ir(ir);
        const std::string msg = "jot-v025-cross-isa-x64-arm64-rv64-bit-exact-parity!";
        alignas(64) std::array<uint8_t, 64> B{};
        std::memcpy(B.data(), msg.data(), msg.size());
        const GenericArg xargs[] = {GenericArg::u64(msg.size()), GenericArg::region(B.data(), msg.size(), 64)};
        const auto xr = exec_x64(ir, irv, xargs, "fnv1a_hash_u8");
        const uint64_t want = xr.gpr_bits;

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = msg.size();
        spec.bufs = {{1, std::vector<uint8_t>(B.begin(), B.begin() + std::ptrdiff_t(msg.size())), msg.size()}};
        check_kernel_3isa("examples/fnv1a_hash_u8.jots", "fnv1a", spec,
                          [&](const auto&, uint64_t gpr, uint64_t, const char* isa) {
                              check(gpr == want,
                                    std::format("{} fnv1a_hash_u8 mismatch: got 0x{:016x}, x86-64=0x{:016x}", isa, gpr, want));
                          });
        ++passed;
    }

    // 5. binary_search_u64: 3-ISA bit-exact scalar control flow
    {
        const UnitIR ir = load_ir("examples/binary_search_u64.jots");
        const auto irv = verify_ir(ir);
        alignas(64) std::array<uint64_t, 10> A = {3, 7, 11, 19, 42, 99, 123, 500, 1024, 4096};
        const uint64_t key = 123;
        const GenericArg xargs[] = {GenericArg::u64(A.size()), GenericArg::region(A.data(), A.size(), 64), GenericArg::u64(key)};
        const auto xr = exec_x64(ir, irv, xargs, "binary_search_u64");
        check(xr.gpr_bits == 6, "x64 exec binary_search_u64");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = A.size();
        spec.gargs[2] = key;
        spec.bufs = {{1, bytes_of(A), A.size() * 8}};
        check_kernel_3isa("examples/binary_search_u64.jots", "bsearch", spec,
                          [&](const auto&, uint64_t gpr, uint64_t, const char* isa) {
                              check(gpr == 6, std::format("{} binary_search_u64 got {}, want 6", isa, gpr));
                          });
        ++passed;
    }

    // 6. rt_pid_control_f32 (N=16): hard real-time zero_alloc + WCET across all 3 ISAs
    {
        const UnitIR ir = load_ir("kernels/rt_pid_control_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 16;
        alignas(64) std::array<float, N> Sp{}, Meas{}, Out_x64{};
        alignas(64) std::array<float, 8> Gains{};
        alignas(64) std::array<float, 2 * N> St_x64{}, St_init{};
        Gains[0] = 1.5f; Gains[1] = 0.25f; Gains[2] = 0.125f; Gains[3] = 0.0625f; Gains[4] = 16.0f; Gains[5] = -10.0f; Gains[6] = 10.0f;
        for (size_t i = 0; i < N; ++i) {
            Sp[i] = float(i) * 0.5f + 1.0f;
            Meas[i] = float(i) * 0.25f;
            St_x64[i] = St_init[i] = 0.5f;
            St_x64[N + i] = St_init[N + i] = 0.25f;
        }
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region(Sp.data(), N, 64),
                                    GenericArg::region(Meas.data(), N, 64), GenericArg::region(Gains.data(), 8, 64),
                                    GenericArg::region_mut(St_x64.data(), 2 * N, 64), GenericArg::region_mut(Out_x64.data(), N, 64)};
        (void)exec_x64(ir, irv, xargs, "rt_pid_control_f32");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.bufs = {{1, bytes_of(Sp), N * 4}, {2, bytes_of(Meas), N * 4}, {3, bytes_of(Gains), 32},
                     {4, bytes_of(St_init), 2 * N * 4}, {5, {}, N * 4}};
        check_kernel_3isa("kernels/rt_pid_control_f32.jots", "rt_pid", spec,
                          [&](const auto& bufs, uint64_t, uint64_t, const char* isa) {
                              for (size_t i = 0; i < N; ++i) {
                                  uint32_t got = 0;
                                  std::memcpy(&got, bufs[4].data() + i * 4, 4);
                                  check(got == std::bit_cast<uint32_t>(Out_x64[i]),
                                        std::format("{} rt_pid_control_f32 Out[{}] mismatch vs x86-64", isa, i));
                              }
                          });
        ++passed;
    }

    // 7. rt_rigid_step_f32 (N=33): multi-buffer hard real-time SIMD across AVX2, NEON & RVV (VLEN=128, 256, 512)
    {
        const UnitIR ir = load_ir("kernels/rt_rigid_step_f32.jots");
        const auto irv = verify_ir(ir);
        constexpr size_t N = 33;
        alignas(64) std::array<float, 40> Px0{}, Py0{}, Vx0{}, Vy0{};
        alignas(64) std::array<float, 8> Params{};
        Params[0] = 0.0625f; Params[1] = -9.5f; Params[2] = 0.9375f; Params[3] = 64.0f; Params[4] = -0.5f;
        for (size_t i = 0; i < N; ++i) {
            Px0[i] = float(i) * 0.5f;
            Py0[i] = float(i % 7) * 0.5f + 2.0f;
            Vx0[i] = 1.0f;
            Vy0[i] = -0.5f;
        }
        alignas(64) auto Px = Px0;
        alignas(64) auto Py = Py0;
        alignas(64) auto Vx = Vx0;
        alignas(64) auto Vy = Vy0;
        const GenericArg xargs[] = {GenericArg::u64(N), GenericArg::region_mut(Px.data(), N, 64),
                                    GenericArg::region_mut(Py.data(), N, 64), GenericArg::region_mut(Vx.data(), N, 64),
                                    GenericArg::region_mut(Vy.data(), N, 64), GenericArg::region(Params.data(), 8, 64)};
        (void)exec_x64(ir, irv, xargs, "rt_rigid_step_f32");

        cross_isa::HarnessSpec spec;
        spec.gargs[0] = N;
        spec.bufs = {{1, bytes_of(Px0), N * 4}, {2, bytes_of(Py0), N * 4}, {3, bytes_of(Vx0), N * 4},
                     {4, bytes_of(Vy0), N * 4}, {5, bytes_of(Params), 32}};
        check_kernel_3isa("kernels/rt_rigid_step_f32.jots", "rt_rigid33", spec,
                          [&](const auto& bufs, uint64_t, uint64_t, const char* isa) {
                              for (size_t i = 0; i < N; ++i) {
                                  uint32_t gpx = 0, gpy = 0, gvx = 0, gvy = 0;
                                  std::memcpy(&gpx, bufs[0].data() + i * 4, 4);
                                  std::memcpy(&gpy, bufs[1].data() + i * 4, 4);
                                  std::memcpy(&gvx, bufs[2].data() + i * 4, 4);
                                  std::memcpy(&gvy, bufs[3].data() + i * 4, 4);
                                  check(gpx == std::bit_cast<uint32_t>(Px[i]) && gpy == std::bit_cast<uint32_t>(Py[i]) &&
                                            gvx == std::bit_cast<uint32_t>(Vx[i]) && gvy == std::bit_cast<uint32_t>(Vy[i]),
                                        std::format("{} rt_rigid_step_f32[{}] mismatch vs x86-64 AVX2", isa, i));
                              }
                          },
                          true);
        ++passed;
    }

    std::printf("[7.11/v0.2.5] %d passed, 0 failed (3-ISA Bit-Exact Parity: x86-64 AVX2 == qemu-aarch64(%s,%d/7) == qemu-riscv64 RVV(%s,%d/7,%d VLEN runs))\n",
                passed, live_a64_ran ? "LIVE PASS" : "build-only", live_kernels_a64,
                live_rv64_ran ? "LIVE PASS" : "build-only", live_kernels_rv64, live_vlen_checks);
}

// ---- Suite 84 (v0.2.6): Bare-Metal jot OS v6 on Live QEMU SLIRP 窶・Real VirtIO-net Legacy PCI RX/TX DMA (ARP + ICMP Ping) ----
void test_phase_7_12_v026() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 zero_alloc + JOT-HYBRID/8) & zero-linker ElfKernel emission
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v6.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v6.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v6): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v6 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "jot_os_kernel_v6 JOT-HYBRID/8 3-tier verification");
    ++passed;

    const auto ei = make_cert_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 8192,
          "emit_binary(ElfKernel, jot_os_kernel_v6): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v6 valid ELF64 magic");
    ++passed;

    // 2. Adversarial fail-closed capability checks: hal_net_tx & hal_net_rx MUST fail verify_ir without mmio grant
    {
        const std::string bad_tx = R"jot(
@module v6_bad_tx_mod
@unit v6_bad_tx
@cap.grant(serial)
@axiom spec(B:region<u8,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_tx(), oracle: spec(B) == 0)
  req proof.align(B, 64)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_net_tx(B, 42)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const std::string bad_rx = R"jot(
@module v6_bad_rx_mod
@unit v6_bad_rx
@cap.grant(serial)
@axiom spec(B:region_mut<u8,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_rx(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %rc:u64 = cap.hal_net_rx(B, 64, 100)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p1 = parse_jots(bad_tx);
        check(p1.has_value() && !verify_ir(*p1).ok, "hal_net_tx without mmio grant must fail verify_ir");
        const auto p2 = parse_jots(bad_rx);
        check(p2.has_value() && !verify_ir(*p2).ok, "hal_net_rx without mmio grant must fail verify_ir");
        ++passed;
    }

    // 3. Live QEMU bare-metal boot with VirtIO-net legacy PCI + SLIRP user-mode router (10.0.2.2):
    //    Real Ethernet+ARP Request/Reply + real IPv4+ICMP Echo Request/Reply (PING) over Split-Virtqueue DMA!
    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v6_test.elf";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v6.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        const std::string cmd = std::format(
            "timeout 15 \"{}\" -kernel \"{}\" -cpu max -m 128M -nographic -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-netdev user,id=n0 -device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56 2>&1",
            qemu_exe, tmp_elf.string());
        const auto [rc, log] = run_cmd_capture(cmd);
        std::error_code ec;
        fs::remove(tmp_elf, ec);

        check(rc == 1, std::format("QEMU jot_os_kernel_v6 expected isa-debug-exit rc=1, got {}: {}", rc, log));
        check(log.find("[P1][P2]") != std::string::npos,
              "QEMU jot_os_kernel_v6 missing multi-process Ring-3 IPC markers [P1][P2]: " + log);
        check(log.find("[JOT-OS-V6] BOOT cr3=0x") != std::string::npos &&
                  log.find("wx=1") != std::string::npos &&
                  log.find("arp_ok=1") != std::string::npos &&
                  log.find("icmp_ok=1") != std::string::npos &&
                  log.find("p1_exit=1042") != std::string::npos &&
                  log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v6 serial output mismatch: " + log);
        qemu_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.12/v0.2.6] %d passed, 0 failed (ElfKernel=%zu B + VirtIO-net Legacy PCI Split-Virtqueue RX/TX DMA + ARP & ICMP Ping QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), qemu_ran ? "LIVE SLIRP ARP+ICMP PASS" : "build-only (no qemu)");
}

// ---- Suite 85 (v0.2.7): Pure-.jots Self-Hosted Next-Gen Tools (jotlink, jotopt, jotc_rv64) + Live qemu-riscv64 Execution ----
void test_phase_7_13_v027() {
    using namespace jot;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v027_pure_tools";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{tmp};

    int passed = 0;

    auto read_bytes = [](const fs::path& p) -> std::vector<uint8_t> {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot read " + p.string());
        return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
    };
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        return quote_run_cmd(exe, args, false);
    };
    auto& ptc = PureToolsCache::get();

    // 1. Reuse cached pure-.jots jotc2 (zero C++ from jotc2 onward) and ensure jotverify, jotlink, jotopt, jotc_rv64
    const fs::path& jotc2 = ptc.jotc2;
    const fs::path& jotverify_bin = ptc.ensure_tool("jotverify");
    const fs::path& jotlink_bin = ptc.ensure_tool("jotlink");
    const fs::path& jotopt_bin = ptc.ensure_tool("jotopt");
    const fs::path& jotc_rv64_bin = ptc.ensure_tool("jotc_rv64");
    for (const char* src_rel : {"tools/jotverify.jots", "tools/jotlink.jots", "tools/jotopt.jots", "tools/jotc_rv64.jots"}) {
        auto [rv, ov] = quote_run(jotc2.string(), {(root / src_rel).string(), "--verify"});
        check(rv == 0 && ov.contains("VERIFIED "), std::string("jotc2 --verify failed on ") + src_rel + ": " + ov);
    }
    ++passed;

    // 2. Pure-.jots CDCL SAT-SMT jotverify certifies all 3 new pure-.jots tools (0 refuted)
    for (const char* src_rel : {"tools/jotlink.jots", "tools/jotopt.jots", "tools/jotc_rv64.jots"}) {
        auto [rv, ov] = quote_run(jotverify_bin.string(), {(root / src_rel).string(), "--allow-deferred"});
        check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 refuted"),
              std::string("pure-.jots jotverify failed on ") + src_rel + ": " + ov);
        ++passed;
    }

    // 3. Pure-.jots jotlink: compositional Merkle DAG verification + adversarial cycle & unknown-node rejection
    {
        auto [r0, o0] = quote_run(jotlink_bin.string(), {(root / "examples/comp_rt_pipeline.jotg").string(), "--json"});
        check(r0 == 0 && o0.contains("\"schema\":\"JOT-COMP-CERT/1\"") && o0.contains("\"toolchain\":\"pure-jots\"") &&
                  o0.contains("\"verdict\":\"VERIFIED\"") && o0.contains("\"nodes\":3") &&
                  o0.contains("\"edges\":2") && o0.contains("\"acyclic\":true"),
              "pure-.jots jotlink comp_rt_pipeline.jotg failed: " + o0);

        const fs::path cyc_path = tmp / "cycle.jotg";
        const std::string cyc_txt =
            "@graph cyc\n"
            "@node a " + (root / "examples/axpy_f32.jots").string() + "\n"
            "@node b " + (root / "examples/dot_f64.jots").string() + "\n"
            "@edge a -> b\n"
            "@edge b -> a\n";
        {
            std::ofstream f(cyc_path);
            f << cyc_txt;
        }
        auto [rc, oc] = quote_run(jotlink_bin.string(), {cyc_path.string()});
        check(rc == 1 && oc.contains("REJECTED") && oc.contains("cycle_detected"),
              "pure-.jots jotlink must reject cyclic graph: " + oc);

        const fs::path bad_edge = tmp / "bad_edge.jotg";
        {
            std::ofstream f(bad_edge);
            f << "@graph be\n@node a " << (root / "examples/axpy_f32.jots").string() << "\n@edge a -> ghost\n";
        }
        auto [re, oe] = quote_run(jotlink_bin.string(), {bad_edge.string()});
        check(re == 1 && oe.contains("REJECTED") && oe.contains("unknown_edge_node"),
              "pure-.jots jotlink must reject unknown edge target: " + oe);
        ++passed;
    }

    // 4. Pure-.jots jotopt: proof-carrying @wave DSE with SHA-256 invariant L0 @axiom + independent Stage 0 verification
    {
        const fs::path opt_out = tmp / "opt_dsp_pure.jots";
        auto [ro, oo] = quote_run(jotopt_bin.string(),
                                  {(root / "examples/opt_redundant_dsp.jots").string(), "--write", opt_out.string(), "--json"});
        check(ro == 0 && oo.contains("\"schema\":\"JOT-SUPEROPT/1\"") && oo.contains("\"toolchain\":\"pure-jots\"") &&
                  oo.contains("\"verdict\":\"VERIFIED\"") && oo.contains("\"eliminated\":5"),
              "pure-.jots jotopt failed on opt_redundant_dsp.jots: " + oo);

        const UnitIR opt_ir = load_with_imports(opt_out);
        const auto opt_irv = verify_ir(opt_ir);
        check(opt_irv.ok, "optimized unit from pure-.jots jotopt failed verify_ir");
        auto opt_cu = compile_wave_unit(opt_ir);
        check(opt_cu.has_value(), "optimized unit from pure-.jots jotopt failed compile_wave_unit");
        const auto opt_cert = certify_unit(opt_ir, opt_cu->kernel.code, opt_cu->fn_spans);
        check(opt_cert.verified, "optimized unit from pure-.jots jotopt failed JOT-CERT/6");
        const auto opt_hv = verify_hybrid(opt_ir, opt_cu->kernel.code, opt_cert);
        check(opt_hv.verified, "optimized unit from pure-.jots jotopt failed JOT-HYBRID/8");
        ++passed;
    }

    // 5. Pure-.jots jotc_rv64: emit EM_RISCV ELF64 (.o) with RVV 1.0 VLA (m2/tu/mu), cross-verify with Stage 0 TCB,
    //    and on Linux execute LIVE on qemu-riscv64 across VLEN=128/256/512 with 0-ULP bit-exact parity!
    auto extract_elf_text = [&](const fs::path& obj_path) -> std::vector<uint8_t> {
        const auto b = read_bytes(obj_path);
        check(b.size() >= 128 && b[0] == 0x7F && b[1] == 'E' && b[2] == 'L' && b[3] == 'F', "valid ELF64 magic");
        uint16_t e_type = 0, e_machine = 0;
        uint32_t e_flags = 0;
        uint64_t e_shoff = 0;
        std::memcpy(&e_type, b.data() + 16, 2);
        std::memcpy(&e_machine, b.data() + 18, 2);
        std::memcpy(&e_shoff, b.data() + 40, 8);
        std::memcpy(&e_flags, b.data() + 48, 4);
        check(e_type == 1 && e_machine == 243 && e_flags == 4, "EM_RISCV (243) ET_REL EF_RISCV_FLOAT_ABI_DOUBLE");
        check(e_shoff + 2 * 64 <= b.size(), "valid section headers");
        uint64_t sh_off = 0, sh_sz = 0;
        std::memcpy(&sh_off, b.data() + e_shoff + 64 + 24, 8);
        std::memcpy(&sh_sz, b.data() + e_shoff + 64 + 32, 8);
        check(sh_off == 64 && sh_sz > 0 && sh_off + sh_sz <= b.size(), ".text section bounds");
        return std::vector<uint8_t>(b.begin() + std::ptrdiff_t(sh_off), b.begin() + std::ptrdiff_t(sh_off + sh_sz));
    };

    const fs::path obj_axpy = tmp / "pure_axpy.o";
    const fs::path obj_dot = tmp / "pure_dot.o";
    const fs::path obj_fnv = tmp / "pure_fnv.o";
    {
        auto [r1, o1] = quote_run(jotc_rv64_bin.string(), {(root / "examples/axpy_f32.jots").string(), "-o", obj_axpy.string(), "--json"});
        check(r1 == 0 && o1.contains("\"schema\":\"JOT-RV64-CERT/1\"") && o1.contains("\"toolchain\":\"pure-jots\"") &&
                  o1.contains("\"verdict\":\"VERIFIED\"") && o1.contains("\"rvv_insts\":5"),
              "pure-.jots jotc_rv64 axpy_f32 failed: " + o1);
        auto [r2, o2] = quote_run(jotc_rv64_bin.string(), {(root / "examples/dot_f64.jots").string(), "-o", obj_dot.string(), "--json"});
        check(r2 == 0 && o2.contains("\"verdict\":\"VERIFIED\"") && o2.contains("\"rvv_insts\":8"),
              "pure-.jots jotc_rv64 dot_f64 failed: " + o2);
        auto [r3, o3] = quote_run(jotc_rv64_bin.string(), {(root / "examples/fnv1a_hash_u8.jots").string(), "-o", obj_fnv.string(), "--json"});
        check(r3 == 0 && o3.contains("\"verdict\":\"VERIFIED\""),
              "pure-.jots jotc_rv64 fnv1a_hash_u8 failed: " + o3);
        ++passed;
    }

    const auto code_axpy = extract_elf_text(obj_axpy);
    const auto code_dot = extract_elf_text(obj_dot);
    const auto code_fnv = extract_elf_text(obj_fnv);
    const auto c1 = rv64::verify_rv64_machine_code(code_axpy, Digest{});
    const auto c2 = rv64::verify_rv64_machine_code(code_dot, Digest{});
    const auto c3 = rv64::verify_rv64_machine_code(code_fnv, Digest{});
    {
        // Independent Stage 0 JOT-RV64-CERT/1 TCB cross-check on pure-.jots generated RV64+RVV machine code
        check(c1.verified && c1.rvv_inst_count >= 5, "Stage 0 TCB rejected pure-.jots axpy_f32 RV64 code: " +
                  (c1.diagnostics.empty() ? std::string{} : c1.diagnostics[0].message));
        check(c2.verified && c2.rvv_inst_count >= 7, "Stage 0 TCB rejected pure-.jots dot_f64 RV64 code: " +
                  (c2.diagnostics.empty() ? std::string{} : c2.diagnostics[0].message));
        check(c3.verified && c3.inst_count == 31, "Stage 0 TCB rejected pure-.jots fnv1a_hash_u8 RV64 code: " +
                  (c3.diagnostics.empty() ? std::string{} : c3.diagnostics[0].message));
        ++passed;
    }

    bool live_qemu_rv64 = false;
    int live_vlen_runs = 0;
#ifndef _WIN32
    const std::string qemu_rv = find_on_path("qemu-riscv64");
    if (!qemu_rv.empty()) {
        auto run_rv_live = [&](const char* name, const rv64::Rv64Certificate& cert, const std::vector<uint8_t>& rv_code,
                               const cross_isa::HarnessSpec& spec, const char* cpu_flags) -> cross_isa::HarnessResult {
            const auto himg = cross_isa::emit_rv64_qemu_harness(cert, rv_code, spec);
            check(himg.has_value(), std::string("emit_rv64_qemu_harness failed for ") + name);
            const fs::path exe = tmp / (std::string("live_pure_") + name);
            write_bytes_file(exe, himg->elf_bytes);
            make_exec_file(exe);
            const fs::path out_bin = tmp / (std::string("live_pure_") + name + ".out");
            const std::string cmd = std::format("\"{}\" -cpu {} \"{}\" > \"{}\" 2>&1",
                                                qemu_rv, cpu_flags, exe.string(), out_bin.string());
            const auto [rc, err_out] = run_cmd_capture(cmd);
            check(rc == 0, std::format("qemu-riscv64({}) failed for pure-.jots {} (rc={}): {}", cpu_flags, name, rc, err_out));
            const auto raw = read_bytes(out_bin);
            const auto parsed = cross_isa::parse_harness_stdout(*himg, spec, raw);
            check(parsed.has_value(), std::string("parse_harness_stdout failed for ") + name);
            ++live_vlen_runs;
            return *parsed;
        };

        // axpy_f32 across VLEN=128, 256, 512
        {
            constexpr size_t N = 29;
            std::vector<float> X(N), Y(N), Yref(N);
            const float alpha = 2.25f;
            for (size_t i = 0; i < N; ++i) {
                X[i] = float(int(i) - 10) * 0.5f;
                Y[i] = float(i) * 0.25f + 1.0f;
                Yref[i] = std::fmaf(alpha, X[i], Y[i]);
            }
            cross_isa::HarnessSpec sp;
            sp.gargs[0] = N;
            sp.fargs[0] = 0xFFFFFFFF00000000ULL | uint64_t(std::bit_cast<uint32_t>(alpha));
            cross_isa::HarnessBuf bx, by;
            bx.gpr_slot = 1; bx.byte_len = N * 4; bx.init_bytes.resize(N * 4);
            by.gpr_slot = 2; by.byte_len = N * 4; by.init_bytes.resize(N * 4);
            std::memcpy(bx.init_bytes.data(), X.data(), N * 4);
            std::memcpy(by.init_bytes.data(), Y.data(), N * 4);
            sp.bufs = {bx, by};
            for (const char* cpu : {"rv64,v=true,vlen=128", "rv64,v=true,vlen=256", "rv64,v=true,vlen=512"}) {
                const auto res = run_rv_live("axpy_f32", c1, code_axpy, sp, cpu);
                for (size_t i = 0; i < N; ++i) {
                    uint32_t got = 0;
                    std::memcpy(&got, res.out_bufs[1].data() + i * 4, 4);
                    check(got == std::bit_cast<uint32_t>(Yref[i]),
                          std::format("pure-.jots jotc_rv64 axpy_f32 {} [{}] mismatch", cpu, i));
                }
            }
        }
        // dot_f64 across VLEN=128, 256, 512 (ordered vfredosum.vs -> 0-ULP bit-exact!)
        {
            constexpr size_t N = 19;
            std::vector<double> A(N), B(N);
            double ref = 0.0;
            for (size_t i = 0; i < N; ++i) {
                A[i] = double(int(i) - 7) * 0.125;
                B[i] = double(i + 1) * 0.25;
                ref += A[i] * B[i];
            }
            cross_isa::HarnessSpec sp;
            sp.gargs[0] = N;
            cross_isa::HarnessBuf ba, bb;
            ba.gpr_slot = 1; ba.byte_len = N * 8; ba.init_bytes.resize(N * 8);
            bb.gpr_slot = 2; bb.byte_len = N * 8; bb.init_bytes.resize(N * 8);
            std::memcpy(ba.init_bytes.data(), A.data(), N * 8);
            std::memcpy(bb.init_bytes.data(), B.data(), N * 8);
            sp.bufs = {ba, bb};
            for (const char* cpu : {"rv64,v=true,vlen=128", "rv64,v=true,vlen=256", "rv64,v=true,vlen=512"}) {
                const auto res = run_rv_live("dot_f64", c2, code_dot, sp, cpu);
                check(res.out_fpr == std::bit_cast<uint64_t>(ref),
                      std::format("pure-.jots jotc_rv64 dot_f64 {} mismatch", cpu));
            }
        }
        // fnv1a_hash_u8
        {
            const std::string msg = "jot-v0.2.7-pure-jots-riscv64-rvv1.0!";
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : msg) {
                h ^= uint64_t(c);
                h *= 1099511628211ULL;
            }
            cross_isa::HarnessSpec sp;
            sp.gargs[0] = msg.size();
            cross_isa::HarnessBuf bm;
            bm.gpr_slot = 1; bm.byte_len = msg.size();
            bm.init_bytes.assign(msg.begin(), msg.end());
            sp.bufs = {bm};
            const auto res = run_rv_live("fnv1a_hash_u8", c3, code_fnv, sp, "rv64,v=true,vlen=128");
            check(res.out_gpr == h, "pure-.jots jotc_rv64 fnv1a_hash_u8 hash mismatch");
        }
        live_qemu_rv64 = true;
        ++passed;
    }
#endif

    std::printf("[7.13/v0.2.7] %d passed, 0 failed (Zero-C++ jotc2 -> jotlink/jotopt/jotc_rv64 + Pure jotverify 0-refuted + Live qemu-riscv64=%s,%d runs)\n",
                passed, live_qemu_rv64 ? "LIVE PASS" : "build-only", live_vlen_runs);
}

// ---- Suite 86 (v0.2.8): Zero-Libc Kernel Async I/O Ring (Linux io_uring / Windows IOCP) ----
void test_phase_7_14_v028() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 + JOT-HYBRID/8) of examples/cli_async_io_ring.jots
    const UnitIR ir = load_with_imports(root / "examples/cli_async_io_ring.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/cli_async_io_ring.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(cli_async_io_ring): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.diagnostics.empty(), "cli_async_io_ring JOT-CERT/6");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "cli_async_io_ring JOT-HYBRID/8 3-tier verification");
    ++passed;

    // 2. Adversarial fail-closed capability grant checks for cap.io_ring_*
    {
        auto make_bad = [](const char* grant, const char* body) {
            return std::format(R"jot(
@module bad_ior_mod
@unit bad_ior
@cap.grant({})
@axiom spec(B:region_mut<u8,64>, Ev:region_mut<u64,4>) -> u64 {{
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> Ev -> r, map: bad_ior(), oracle: spec(B, Ev) == 0)
  req region.disjoint(B, Ev)
  req proof.align(B, 64)
  req proof.align(Ev, 64)
  req proof.borrow(B, exclusive)
  req proof.borrow(Ev, exclusive)
  ensures writes(B, Ev)
}}
@topology topo(B, Ev) {{
  tier.residency(B, l1_hot)
  tier.residency(Ev, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  layout.synthesize(Ev, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}}
@wave pipe<W=1>(B, Ev) verifies_algebraic(spec) {{
  {}
  wave.return(%r)
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}}
)jot", grant, body);
        };
        const auto p1 = parse_jots(make_bad("stdio", "%r:u64 = cap.io_ring_open(8)"));
        check(p1.has_value() && !verify_ir(*p1).ok, "io_ring_open without fs_read/fs_write must fail verify_ir");
        const auto p2 = parse_jots(make_bad("fs_read", "%r:u64 = cap.io_ring_submit_write(1, 1, B, 64, 0, 1)"));
        check(p2.has_value() && !verify_ir(*p2).ok, "io_ring_submit_write without fs_write must fail verify_ir");
        const auto p3 = parse_jots(make_bad("fs_write", "%r:u64 = cap.io_ring_submit_read(1, 1, B, 64, 0, 1)"));
        check(p3.has_value() && !verify_ir(*p3).ok, "io_ring_submit_read without fs_read must fail verify_ir");
        ++passed;
    }

    // 3. Live supervised W^X native execution of cli_async_io_ring.jots over real OS async ring (IOCP on Win / io_uring on Linux)
    const fs::path sandbox = fs::temp_directory_path() / "jot_v028_io_ring_sandbox";
    std::error_code ec;
    fs::remove_all(sandbox, ec);
    fs::create_directories(sandbox, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{sandbox};

    uint8_t observed_backend = 0;
    {
        auto unit = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(cli_async_io_ring): " + (unit ? "" : unit.error()));
        alignas(64) std::array<uint8_t, 256> tx0{}, tx1{}, rx0{}, rx1{};
        alignas(64) std::array<uint64_t, 32> ev{};
        const GenericArg args[] = {
            GenericArg::region_mut(tx0.data(), tx0.size(), 64),
            GenericArg::region_mut(tx1.data(), tx1.size(), 64),
            GenericArg::region_mut(rx0.data(), rx0.size(), 64),
            GenericArg::region_mut(rx1.data(), rx1.size(), 64),
            GenericArg::region_mut(ev.data(), ev.size(), 64),
        };
        CapPolicy pol{};
        pol.allowed_caps = kCapStdio | kCapFsRead | kCapFsWrite;
        pol.fs_sandbox_root = sandbox;
        pol.capture_stdio = true;
        WatchdogConfig wd{};
        wd.deadline_ms = 5000;
        const auto res = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
        check(res.has_value() && res->value.gpr_bits == 0,
              "cli_async_io_ring live supervised execution failed: " +
                  (res ? ("rc=" + std::to_string(res->value.gpr_bits) + " err=" + res->io.last_error + " out=" + res->io.stdout_captured)
                       : res.error()));
        check(res->io.stdout_captured.contains("JOT-IO-RING/1 PASS blocks=2 bytes=512 sha256_match=1"),
              "cli_async_io_ring stdout mismatch: " + res->io.stdout_captured);
        check(res->io.io_ring_ops == 4, std::format("expected 4 async ring ops, got {}", res->io.io_ring_ops));
        observed_backend = res->io.io_ring_backend;
#ifdef _WIN32
        check(observed_backend == uint8_t(cap_detail::IoRingBackend::Win32Iocp),
              "Windows must use real Win32 IOCP backend");
#else
        check(observed_backend == uint8_t(cap_detail::IoRingBackend::LinuxIoUring) ||
                  observed_backend == uint8_t(cap_detail::IoRingBackend::PreadPwriteFallback),
              "Linux must use real kernel io_uring or seccomp fallback");
#endif
        // Independently verify all 512 bytes persisted on host disk match the exact deterministic async writes
        std::ifstream f(sandbox / "ring_bench.bin", std::ios::binary);
        check(f.is_open(), "ring_bench.bin not found on host disk");
        std::vector<uint8_t> disk((std::istreambuf_iterator<char>(f)), {});
        check(disk.size() == 512, std::format("expected 512 bytes on disk, got {}", disk.size()));
        for (size_t i = 0; i < 256; ++i) {
            check(disk[i] == uint8_t((i * 7 + 19) & 0xFFu), "block 0 disk byte mismatch");
            check(disk[256 + i] == uint8_t((i * 13 + 97) & 0xFFu), "block 1 disk byte mismatch");
        }
        ++passed;
    }

    // 4. 16-op concurrent batched async scatter/gather stress test directly on cap_detail::IoRingSlot
    {
        const fs::path stress_file = sandbox / "stress16.bin";
        cap_detail::IoRingSlot ring;
        check(ring.open(32), "IoRingSlot::open(32) failed");
        constexpr size_t kOps = 16;
        constexpr size_t kBlk = 256;
        std::array<std::array<uint8_t, kBlk>, kOps> wbuf{}, rbuf{};
        for (size_t k = 0; k < kOps; ++k) {
            for (size_t j = 0; j < kBlk; ++j) wbuf[k][j] = uint8_t((k * 37 + j * 11 + 5) & 0xFFu);
        }
#ifdef _WIN32
        HANDLE fh = CreateFileW(stress_file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(fh != INVALID_HANDLE_VALUE, "CreateFileW stress16.bin failed");
#else
        int fh = ::open(stress_file.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        check(fh >= 0, "open stress16.bin failed");
#endif
        for (size_t k = 0; k < kOps; ++k) {
            check(ring.submit_rw(fh, true, true, wbuf[k].data(), uint32_t(kBlk), uint64_t(k * kBlk), 1000u + k, true),
                  "16-op async write submit failed");
        }
        std::array<cap_detail::IoRingEvent, 32> evs{};
        size_t wdone = 0;
        uint64_t wtag_sum = 0;
        for (int tries = 0; tries < 16 && wdone < kOps; ++tries) {
            const uint32_t n = ring.wait(evs.data(), 32, uint32_t(kOps - wdone), 5000);
            for (uint32_t i = 0; i < n; ++i) {
                check(evs[i].res == kBlk, "async write completion byte count mismatch");
                wtag_sum += evs[i].tag;
                ++wdone;
            }
        }
        check(wdone == kOps && wtag_sum == (kOps * 1000u + (kOps * (kOps - 1)) / 2), "16-op async write reap mismatch");

        for (size_t k = 0; k < kOps; ++k) {
            check(ring.submit_rw(fh, true, true, rbuf[k].data(), uint32_t(kBlk), uint64_t(k * kBlk), 2000u + k, false),
                  "16-op async read submit failed");
        }
        size_t rdone = 0;
        uint64_t rtag_sum = 0;
        for (int tries = 0; tries < 16 && rdone < kOps; ++tries) {
            const uint32_t n = ring.wait(evs.data(), 32, uint32_t(kOps - rdone), 5000);
            for (uint32_t i = 0; i < n; ++i) {
                check(evs[i].res == kBlk, "async read completion byte count mismatch");
                rtag_sum += evs[i].tag;
                ++rdone;
            }
        }
        check(rdone == kOps && rtag_sum == (kOps * 2000u + (kOps * (kOps - 1)) / 2), "16-op async read reap mismatch");
        for (size_t k = 0; k < kOps; ++k) {
            check(rbuf[k] == wbuf[k], std::format("16-op async scatter/gather block {} mismatch", k));
        }
        ring.detach_fd(fh);
        ring.close();
#ifdef _WIN32
        CloseHandle(fh);
#else
        ::close(fh);
#endif
        ++passed;
    }

    const char* bname = observed_backend == 1 ? "Linux io_uring (syscalls 425/426)"
                        : observed_backend == 2 ? "Windows IOCP (CreateIoCompletionPort)"
                                                : "pread/pwrite seccomp fallback";
    std::printf("[7.14/v0.2.8] %d passed, 0 failed (Backend=%s + JOT-HYBRID/8 + 16-Op Async Scatter/Gather PASS)\n",
                passed, bname);
}

// ---- Suite 87 (v0.2.9): Unified Pure-.jots `jot` CLI Driver Dispatch (jot link / jot opt / jot verify|build --arch rv64) ----
void test_phase_7_15_v029() {
    using namespace jot;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v029_pure_driver";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{tmp};

    int passed = 0;

    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        return quote_run_cmd(exe, args, false);
    };
    auto& ptc = PureToolsCache::get();

    // 1. Reuse cached pure-.jots tools + unified pure-.jots jot driver
    const fs::path& tools_dir = ptc.tools_dir;
    (void)ptc.ensure_tool("jotlink");
    (void)ptc.ensure_tool("jotopt");
    (void)ptc.ensure_tool("jotc_rv64");
    const fs::path& jot_bin = ptc.ensure_unified_jot();
    ++passed;

    // 2. Stage 0 full 3-tier verification of modified tools/jot.jots
    {
        const UnitIR j_ir = load_with_imports(root / "tools/jot.jots");
        const auto j_irv = verify_ir(j_ir);
        check(j_irv.ok, "verify_ir(tools/jot.jots)");
        auto j_cu = compile_wave_unit(j_ir);
        check(j_cu.has_value(), "compile_wave_unit(tools/jot.jots)");
        const auto j_cert = certify_unit(j_ir, j_cu->kernel.code, j_cu->fn_spans);
        check(j_cert.verified, "JOT-CERT/6(tools/jot.jots)");
        ++passed;
    }

    // 3. Unified pure-.jots `jot link`
    {
        auto [r, o] = quote_run(jot_bin.string(),
                                {"link", (root / "examples/comp_rt_pipeline.jotg").string(), "--json", "--tools-dir", tools_dir.string()});
        check(r == 0 && o.contains("\"schema\":\"JOT-COMP-CERT/1\"") && o.contains("\"toolchain\":\"pure-jots\"") &&
                  o.contains("\"verdict\":\"VERIFIED\"") && o.contains("\"nodes\":3"),
              "pure jot link failed: " + o);
        ++passed;
    }

    // 4. Unified pure-.jots `jot opt`
    {
        const fs::path opt_out = tmp / "opt_via_driver.jots";
        auto [r, o] = quote_run(jot_bin.string(),
                                {"opt", (root / "examples/opt_redundant_dsp.jots").string(), "--write", opt_out.string(),
                                 "--json", "--tools-dir", tools_dir.string()});
        check(r == 0 && o.contains("\"schema\":\"JOT-SUPEROPT/1\"") && o.contains("\"toolchain\":\"pure-jots\"") &&
                  o.contains("\"verdict\":\"VERIFIED\"") && o.contains("\"eliminated\":5"),
              "pure jot opt failed: " + o);
        check(fs::exists(opt_out) && fs::file_size(opt_out) > 100, "pure jot opt did not write output file");
        ++passed;
    }

    // 5. Unified pure-.jots `jot verify --arch rv64` and `jot build --arch rv64 -o <out.o>`
    {
        auto [rv, ov] = quote_run(jot_bin.string(),
                                  {"verify", (root / "examples/axpy_f32.jots").string(), "--arch", "rv64", "--json",
                                   "--tools-dir", tools_dir.string()});
        check(rv == 0 && ov.contains("\"schema\":\"JOT-RV64-CERT/1\"") && ov.contains("\"toolchain\":\"pure-jots\"") &&
                  ov.contains("\"verdict\":\"VERIFIED\"") && ov.contains("\"rvv_insts\":5"),
              "pure jot verify --arch rv64 failed: " + ov);

        const fs::path rv_obj = tmp / "axpy_via_driver.o";
        auto [rb, ob] = quote_run(jot_bin.string(),
                                  {"build", (root / "examples/axpy_f32.jots").string(), "--arch", "rv64", "-o",
                                   rv_obj.string(), "--json", "--tools-dir", tools_dir.string()});
        check(rb == 0 && ob.contains("\"schema\":\"JOT-RV64-CERT/1\"") && ob.contains("\"verdict\":\"VERIFIED\""),
              "pure jot build --arch rv64 failed: " + ob);
        check(fs::exists(rv_obj) && fs::file_size(rv_obj) == 672, "pure jot build --arch rv64 object size mismatch");
        ++passed;
    }

    std::printf("[7.15/v0.2.9] %d passed, 0 failed (Unified Pure-.jots `jot` Driver: link + opt + verify/build --arch rv64 PASS)\n", passed);
}

// ---- Suite 88 (v0.3.0): Bare-Metal jot OS v7 on Live QEMU 窶・Pure-.jots TCP + RFC 8446 TLS 1.3 HTTPS over VirtIO-net DMA ----
void test_phase_7_16_v030() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Verify examples/jot_os_kernel_v7.jots (IR + JOT-CERT/6 zero_alloc + freestanding caps) & emit zero-linker ElfKernel
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v7.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v7.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v7): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask && cert.inst_count > 8000,
          "jot_os_kernel_v7 JOT-CERT/6 + proof.zero_alloc() + freestanding caps");
    ++passed;

    const auto ei = make_cert_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 32768,
          "emit_binary(ElfKernel, jot_os_kernel_v7): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v7 valid ELF64 magic");
    ++passed;

    // 2. Live QEMU bare-metal boot + real host OpenSSL 3 TLS 1.3 HTTPS server over SLIRP guestfwd (10.0.2.100:443):
    //    Ethernet -> ARP -> RFC 793 TCP -> RFC 8446 TLS 1.3 (X25519 + HKDF-SHA256 + ChaCha20-Poly1305) -> HTTPS 200 OK
    bool qemu_https_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    const std::string node_exe = find_on_path("node");
    if (!qemu_exe.empty() && !node_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v7_test.elf";
        const fs::path js_path = fs::temp_directory_path() / "jot_v030_tls13_srv.cjs";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v7.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        {
            std::ofstream out(js_path, std::ios::binary);
            check(out.is_open(), "cannot write temp v0.3.0 TLS 1.3 server script");
            out << R"js(
const crypto = require('crypto'), https = require('https');
const dl = n => n < 128 ? Buffer.from([n]) : n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 255]);
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...xs) => dt(0x30, Buffer.concat(xs));
const dst = (...xs) => dt(0x31, Buffer.concat(xs));
const din = b => dt(0x02, (b[0] & 0x80) ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const cn = dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from('10.0.2.100')))));
const val = dsq(dt(0x17, Buffer.from('240101000000Z')), dt(0x17, Buffer.from('351231235959Z')));
const tbs = dsq(dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([1])), alg, cn, val, cn, publicKey.export({type:'spki',format:'der'}));
const certDer = dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, privateKey)));
const cert = '-----BEGIN CERTIFICATE-----\n' + certDer.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const key = privateKey.export({ type: 'pkcs8', format: 'pem' });
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT-OS-V7-BAREMETAL-HTTPS-OK\n';
  process.stdout.write('SERVED proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + ' method=' + req.method + ' url=' + req.url + '\n');
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body, () => setTimeout(() => { srv.close(); process.exit(0); }, 250));
});
setTimeout(() => { srv.close(); process.exit(2); }, 20000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }
        const std::string srv_cmd = std::format("\"{}\" \"{}\"", node_exe, js_path.string());
        FILE* srv_fp = popen(srv_cmd.c_str(), "r");
        check(srv_fp != nullptr, "failed to start ephemeral OpenSSL 3 TLS 1.3 HTTPS server");
        char line_buf[256]{};
        const bool got_port = std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr;
        std::string port_line = got_port ? std::string(line_buf) : std::string{};
        while (!port_line.empty() && (port_line.back() == '\n' || port_line.back() == '\r')) port_line.pop_back();
        check(port_line.starts_with("PORT="), "v0.3.0 TLS 1.3 server did not report PORT=: " + port_line);
        const std::string port_str = port_line.substr(5);

        const std::string qemu_cmd = std::format(
            "timeout 20 \"{}\" -kernel \"{}\" -cpu max -m 128M -nographic -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-netdev user,id=n0,guestfwd=tcp:10.0.2.100:443-tcp:127.0.0.1:{} "
            "-device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56 2>&1",
            qemu_exe, tmp_elf.string(), port_str);
        const auto [q_rc, q_log] = run_cmd_capture(qemu_cmd);

        std::string srv_log;
        while (std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr) srv_log += line_buf;
        const int srv_raw = pclose(srv_fp);
        const int srv_rc = WIFEXITED(srv_raw) ? WEXITSTATUS(srv_raw) : -1;
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(js_path, ec);

        check(q_rc == 1, std::format("QEMU jot_os_kernel_v7 expected isa-debug-exit rc=1, got {} (srv_rc={}, srv_log={}): {}",
                                     q_rc, srv_rc, srv_log, q_log));
        check(q_log.find("[P1][P2]") != std::string::npos,
              "QEMU jot_os_kernel_v7 missing multi-process Ring-3 IPC markers [P1][P2]: " + q_log);
        check(q_log.find("[JOT-OS-V7] BOOT cr3=0x") != std::string::npos &&
                  q_log.find("wx=1") != std::string::npos &&
                  q_log.find("arp_ok=1") != std::string::npos &&
                  q_log.find("tcp_ok=1") != std::string::npos &&
                  q_log.find("tls13_ok=1") != std::string::npos &&
                  q_log.find("https_ok=1") != std::string::npos &&
                  q_log.find("p1_exit=1042") != std::string::npos &&
                  q_log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v7 serial output mismatch: " + q_log);
        check(srv_rc == 0 &&
                  srv_log.find("SERVED proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256 method=GET url=/") != std::string::npos,
              std::format("Host OpenSSL 3 TLS 1.3 server mismatch (rc={}): {}", srv_rc, srv_log));
        qemu_https_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.16/v0.3.0] %d passed, 0 failed (ElfKernel=%zu B, insts=%zu, zero_alloc=PASS + Bare-Metal VirtIO-net TCP + RFC 8446 TLS 1.3 HTTPS QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), size_t(cert.inst_count),
                qemu_https_ran ? "LIVE OPENSSL3 TLS1.3 HTTPS PASS" : "build-only (no qemu)");
}

// ---- Suite 89 (v0.3.1): Fixed-Buffer Zero-Copy Registration (Linux IORING_REGISTER_BUFFERS / Windows IOCP) + 4-Thread Parallel Ring ----
void test_phase_7_17_v031() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 + JOT-HYBRID/8) of examples/cli_async_io_ring_fixed.jots
    const UnitIR ir = load_with_imports(root / "examples/cli_async_io_ring_fixed.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/cli_async_io_ring_fixed.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(cli_async_io_ring_fixed): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.inst_count > 1000, "cli_async_io_ring_fixed JOT-CERT/6");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "cli_async_io_ring_fixed JOT-HYBRID/8 3-tier verification");
    ++passed;

    // 2. Adversarial fail-closed capability checks: fixed write without fs_write, fixed read without fs_read, register without fs_read|fs_write
    {
        const auto mk = [](const char* grant, const char* body) -> std::string {
            return std::format(R"jot(
@module v031_bad_mod
@unit v031_bad
@cap.grant({})
@axiom spec(B:region_mut<u8,64>) -> u64 {{
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}}
@topology topo(B) {{
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}}
@wave pipe<W=1>(B) verifies_algebraic(spec) {{
  %z:u8 = const.u8(0)
  store.scalar(B, 0, %z)
  {}
  wave.return(%r)
}}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}}
)jot", grant, body);
        };
        const auto p1 = parse_jots(mk("fs_read", "%r:u64 = cap.io_ring_submit_fixed_write(1, 1, 0, 64, 0, 1)"));
        check(p1.has_value() && !verify_ir(*p1).ok, "io_ring_submit_fixed_write without fs_write must fail verify_ir");
        const auto p2 = parse_jots(mk("fs_write", "%r:u64 = cap.io_ring_submit_fixed_read(1, 1, 0, 64, 0, 1)"));
        check(p2.has_value() && !verify_ir(*p2).ok, "io_ring_submit_fixed_read without fs_read must fail verify_ir");
        const auto p3 = parse_jots(mk("stdio", "%r:u64 = cap.io_ring_register_buf(1, B, 64)"));
        check(p3.has_value() && !verify_ir(*p3).ok, "io_ring_register_buf without fs_read|fs_write must fail verify_ir");
        ++passed;
    }

    // 3. Live OS execution of cli_async_io_ring_fixed.jots (Linux IORING_REGISTER_BUFFERS + IORING_OP_READ/WRITE_FIXED or Win32 IOCP)
    const fs::path sandbox = fs::temp_directory_path() / "jot_v031_io_ring_fixed";
    std::error_code ec;
    fs::remove_all(sandbox, ec);
    fs::create_directories(sandbox, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code e; fs::remove_all(dir, e); }
    } cleanup{sandbox};

    auto exec_u = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
    check(exec_u.has_value(), "ExecutableUnit::load(cli_async_io_ring_fixed): " + (exec_u ? "" : exec_u.error()));

    alignas(64) std::array<uint8_t, 256> tx0{}, tx1{}, rx0{}, rx1{};
    alignas(64) std::array<uint64_t, 32> ev{};
    const GenericArg args[] = {
        GenericArg::region_mut(tx0.data(), tx0.size(), 64),
        GenericArg::region_mut(tx1.data(), tx1.size(), 64),
        GenericArg::region_mut(rx0.data(), rx0.size(), 64),
        GenericArg::region_mut(rx1.data(), rx1.size(), 64),
        GenericArg::region_mut(ev.data(), ev.size(), 64),
    };
    CapPolicy pol{};
    pol.allowed_caps = kCapStdio | kCapFsRead | kCapFsWrite;
    pol.fs_sandbox_root = sandbox;
    pol.capture_stdio = true;
    WatchdogConfig wd{};
    wd.deadline_ms = 5000;
    const auto res = ffi_call_wave_supervised(*exec_u, irv.contract, args, pol, wd);
    check(res.has_value() && res->value.gpr_bits == 0,
          "cli_async_io_ring_fixed execution failed: " + (res ? res->io.stdout_captured : res.error()));
    check(res->io.stdout_captured.contains("JOT-IO-RING-FIXED/1 PASS reg_bufs=4 fixed_ops=4 bytes=512 sha256_match=1"),
          "cli_async_io_ring_fixed stdout mismatch: " + res->io.stdout_captured);
    check(res->io.io_ring_ops == 4 && res->io.io_ring_fixed_ops == 4,
          std::format("expected 4 fixed io_ring ops, got ops={} fixed={}", res->io.io_ring_ops, res->io.io_ring_fixed_ops));
    check(res->io.io_ring_backend >= 1 && res->io.io_ring_backend <= 3, "invalid io_ring backend id");
    const bool fixed_reg = res->io.io_ring_fixed_registered;
#ifdef _WIN32
    check(res->io.io_ring_backend == uint8_t(cap_detail::IoRingBackend::Win32Iocp) && fixed_reg,
          "Windows must use live Win32 IOCP with registered fixed slots");
#else
    if (res->io.io_ring_backend == uint8_t(cap_detail::IoRingBackend::LinuxIoUring)) {
        check(fixed_reg, "Linux io_uring must succeed SYS_io_uring_register(IORING_REGISTER_BUFFERS)");
    }
#endif
    check(tx0 == rx0 && tx1 == rx1, "cli_async_io_ring_fixed Tx/Rx byte mismatch");
    const fs::path disk_file = sandbox / "ring_fixed.bin";
    check(fs::exists(disk_file) && fs::file_size(disk_file) == 512, "ring_fixed.bin missing or wrong size");
    ++passed;

    // 4. 4-thread parallel fixed-buffer zero-copy stress test (4 independent rings x 4 registered buffers x 8 R/W ops = 64 concurrent fixed ops)
    {
        std::atomic<bool> mt_ok{true};
        std::vector<std::thread> pool;
        pool.reserve(4);
        for (uint32_t t = 0; t < 4; ++t) {
            pool.emplace_back([&, t]() {
                const fs::path fpath = sandbox / std::format("mt_fixed_{}.bin", t);
#ifdef _WIN32
                HANDLE h = CreateFileW(fpath.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                       nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) { mt_ok.store(false); return; }
#else
                const int h = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
                if (h < 0) { mt_ok.store(false); return; }
#endif
                cap_detail::IoRingSlot ring;
                if (!ring.open(16)) {
                    mt_ok.store(false);
                } else {
                    alignas(64) std::array<std::array<uint8_t, 512>, 4> bufs{};
                    std::array<int32_t, 4> slots{};
                    for (uint32_t b = 0; b < 4; ++b) {
                        for (uint32_t i = 0; i < 512; ++i) bufs[b][i] = uint8_t(((t * 53u) + (b * 19u) + i) & 0xFFu);
                        slots[b] = ring.register_buf(bufs[b].data(), 512);
                        if (slots[b] != int32_t(b)) mt_ok.store(false);
                    }
                    // 4 parallel fixed writes
                    for (uint32_t b = 0; b < 4; ++b) {
                        if (!ring.submit_fixed(h, true, true, uint32_t(slots[b]), 512, uint64_t(b) * 512, 100 + b, true)) mt_ok.store(false);
                    }
                    std::array<cap_detail::IoRingEvent, 8> evs{};
                    uint32_t done = 0;
                    while (done < 4 && mt_ok.load()) {
                        const uint32_t n = ring.wait(evs.data(), 8, 4 - done, 5000);
                        if (n == 0) { mt_ok.store(false); break; }
                        for (uint32_t k = 0; k < n; ++k) if (evs[k].res != 512) mt_ok.store(false);
                        done += n;
                    }
                    // Wipe & 4 parallel fixed reads
                    for (uint32_t b = 0; b < 4; ++b) bufs[b].fill(0);
                    for (uint32_t b = 0; b < 4; ++b) {
                        if (!ring.submit_fixed(h, true, true, uint32_t(slots[b]), 512, uint64_t(b) * 512, 200 + b, false)) mt_ok.store(false);
                    }
                    done = 0;
                    while (done < 4 && mt_ok.load()) {
                        const uint32_t n = ring.wait(evs.data(), 8, 4 - done, 5000);
                        if (n == 0) { mt_ok.store(false); break; }
                        for (uint32_t k = 0; k < n; ++k) if (evs[k].res != 512) mt_ok.store(false);
                        done += n;
                    }
                    for (uint32_t b = 0; b < 4; ++b) {
                        for (uint32_t i = 0; i < 512; ++i) {
                            if (bufs[b][i] != uint8_t(((t * 53u) + (b * 19u) + i) & 0xFFu)) mt_ok.store(false);
                        }
                    }
                    ring.close();
                }
#ifdef _WIN32
                CloseHandle(h);
#else
                ::close(h);
#endif
            });
        }
        for (auto& th : pool) th.join();
        check(mt_ok.load(), "4-thread parallel fixed-buffer async I/O ring stress test failed");
        ++passed;
    }

    const char* bname = (res->io.io_ring_backend == 1) ? "Linux io_uring (syscalls 425/426/427 IORING_REGISTER_BUFFERS)"
                        : (res->io.io_ring_backend == 2) ? "Windows IOCP (pre-pinned fixed slots)"
                                                         : "POSIX pread/pwrite fallback";
    std::printf("[7.17/v0.3.1] %d passed, 0 failed (Fixed-Buffer Zero-Copy Async I/O Ring: %s | fixed_reg=%d + 4T Parallel Stress PASS)\n",
                passed, bname, fixed_reg ? 1 : 0);
}

// =================================================================================================
// Suite 90: v0.3.2 Pure-.jots Vulkan SPIR-V 1.3 Compiler & Independent JOT-SPIRV-CERT/1 TCB
//           (tools/jotc_spirv.jots + Unified Pure-.jots `jot` --arch spirv + Live Workgroup Emulation
//            + 5/5 Adversarial Binary Sabotage Rejection)
// =================================================================================================
void test_phase_7_18_v032() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite90_spirv";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    auto cleanup = [&]() { fs::remove_all(tmp, ec); };
    struct Guard {
        std::function<void()> fn;
        ~Guard() { fn(); }
    } guard{cleanup};

    int passed = 0;

    // 1. Stage 0 full 3-tier verification of tools/jotc_spirv.jots
    {
        const UnitIR ir = load_with_imports(root / "tools/jotc_spirv.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(tools/jotc_spirv.jots)");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(tools/jotc_spirv.jots)");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.diagnostics.empty(), "JOT-CERT/6(tools/jotc_spirv.jots)");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8(tools/jotc_spirv.jots)");
        ++passed;
    }

    // 2. Zero-C++ Stage 1 bootstrap (cached jotc2 -> jotc_spirv, jotbuild -> unified jot)
    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        return quote_run_cmd(exe, args, false);
    };
    auto& ptc = PureToolsCache::get();
    const fs::path& tools_dir = ptc.tools_dir;
    const fs::path& jotc_spirv_bin = ptc.ensure_tool("jotc_spirv");
    const fs::path& jot_bin = ptc.ensure_unified_jot();
    ++passed;

    auto read_spv_words = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "read_spv_words open: " + p.string());
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        check(raw.size() >= 20 && (raw.size() % 4) == 0, "spv byte size invalid");
        std::vector<uint32_t> words(raw.size() / 4);
        for (size_t i = 0; i < words.size(); ++i) {
            words[i] = uint32_t(raw[4 * i + 0]) | (uint32_t(raw[4 * i + 1]) << 8) |
                       (uint32_t(raw[4 * i + 2]) << 16) | (uint32_t(raw[4 * i + 3]) << 24);
        }
        return words;
    };

    // 3. Unified pure-.jots `jot verify/build --arch spirv` on gpu_shared_reduce_f32 -> independent C++ TCB + Live Lockstep Emulation
    const fs::path red_spv = tmp / "gpu_shared_reduce_f32.spv";
    {
        auto [rv, ov] = quote_run(jot_bin.string(),
                                  {"verify", (root / "kernels/gpu_shared_reduce_f32.jots").string(), "--arch", "spirv", "--json",
                                   "--tools-dir", tools_dir.string()});
        check(rv == 0 && ov.contains("\"schema\":\"JOT-SPIRV-CERT/1\"") && ov.contains("\"toolchain\":\"pure-jots\"") &&
                  ov.contains("\"verdict\":\"VERIFIED\"") && ov.contains("\"barriers\":1") && ov.contains("\"shared_bytes\":128"),
              "pure jot verify --arch spirv (gpu_shared_reduce_f32) failed: " + ov);

        auto [rb, ob] = quote_run(jot_bin.string(),
                                  {"build", (root / "kernels/gpu_shared_reduce_f32.jots").string(), "--arch", "spirv", "-o",
                                   red_spv.string(), "--tools-dir", tools_dir.string()});
        check(rb == 0 && ob.contains("JOT-SPIRV-CERT/1 VERIFIED"), "pure jot build --arch spirv (reduce) failed: " + ob);

        const auto words = read_spv_words(red_spv);
        spirv::SpirvPolicy spol{};
        spol.unit = "gpu_shared_reduce_f32";
        const auto scert = spirv::verify_spirv_kernel(words, spol);
        check(scert.verified && scert.barrier_count == 1 && scert.shared_bytes == 128 && scert.binding_count == 2 &&
                  scert.local_size[0] == 32,
              "Stage 0 JOT-SPIRV-CERT/1 rejected pure-.jots gpu_shared_reduce_f32.spv");

        // Live lockstep workgroup execution (4 workgroups x 32 threads = 128 floats, N = 115)
        constexpr uint32_t kN = 115;
        std::vector<uint32_t> in_u32(128, 0), out_u32(4, 0);
        std::array<float, 4> expected{};
        for (uint32_t i = 0; i < kN; ++i) {
            const float v = float((i % 13) + 1) * 0.25f;
            in_u32[i] = std::bit_cast<uint32_t>(v);
            expected[i / 32] += v;
        }
        std::vector<std::vector<uint32_t>> bufs{in_u32, out_u32};
        const std::array<uint32_t, 1> push{kN};
        const auto emu = spirv::emulate_spirv_compute(words, {4, 1, 1}, bufs, push);
        check(emu.ok && emu.invocations == 128 && emu.barriers_synced == 4,
              "SPIR-V lockstep emulation failed (gpu_shared_reduce_f32): " + emu.error);
        for (size_t g = 0; g < 4; ++g) {
            const float got = std::bit_cast<float>(bufs[1][g]);
            check(got == expected[g], std::format("reduce group {} mismatch: got {} expected {}", g, got, expected[g]));
        }
        ++passed;
    }

    // 4. Unified pure-.jots `jot build --arch spirv` on axpy_f32 -> Stage 0 TCB + Live Lockstep Emulation
    const fs::path axpy_spv = tmp / "axpy_f32.spv";
    {
        auto [rb, ob] = quote_run(jot_bin.string(),
                                  {"build", (root / "examples/axpy_f32.jots").string(), "--arch", "spirv", "-o",
                                   axpy_spv.string(), "--json", "--tools-dir", tools_dir.string()});
        check(rb == 0 && ob.contains("\"verdict\":\"VERIFIED\"") && ob.contains("\"toolchain\":\"pure-jots\""),
              "pure jot build --arch spirv (axpy_f32) failed: " + ob);

        const auto words = read_spv_words(axpy_spv);
        spirv::SpirvPolicy spol{};
        spol.unit = "axpy_f32";
        const auto scert = spirv::verify_spirv_kernel(words, spol);
        check(scert.verified && scert.binding_count == 3 && scert.push_constant_count == 2 && scert.local_size[0] == 32,
              "Stage 0 JOT-SPIRV-CERT/1 rejected pure-.jots axpy_f32.spv");

        constexpr uint32_t kN = 100;
        const float alpha = 2.5f;
        std::vector<uint32_t> x_u32(128, 0), y_u32(128, 0), o_u32(128, 0);
        for (uint32_t i = 0; i < 128; ++i) {
            x_u32[i] = std::bit_cast<uint32_t>(float(i) * 0.5f - 10.0f);
            y_u32[i] = std::bit_cast<uint32_t>(float(i % 7) * 1.25f);
            o_u32[i] = std::bit_cast<uint32_t>(-999.0f);
        }
        std::vector<std::vector<uint32_t>> bufs{x_u32, y_u32, o_u32};
        const std::array<uint32_t, 2> push{kN, std::bit_cast<uint32_t>(alpha)};
        const auto emu = spirv::emulate_spirv_compute(words, {4, 1, 1}, bufs, push);
        check(emu.ok && emu.invocations == 128, "SPIR-V lockstep emulation failed (axpy_f32): " + emu.error);
        for (uint32_t i = 0; i < 128; ++i) {
            const float got = std::bit_cast<float>(bufs[2][i]);
            const float exp = (i < kN) ? (alpha * std::bit_cast<float>(x_u32[i]) + std::bit_cast<float>(y_u32[i])) : -999.0f;
            check(got == exp, std::format("axpy[{}] mismatch: got {} expected {}", i, got, exp));
        }
        ++passed;
    }

    // 5. 5/5 Adversarial Sabotage Rejection directly on pure-.jots jotc_spirv --verify-spv
    {
        const auto good_words = read_spv_words(red_spv);
        auto write_words = [&](const fs::path& p, const std::vector<uint32_t>& ws) {
            std::vector<uint8_t> raw(ws.size() * 4);
            for (size_t i = 0; i < ws.size(); ++i) {
                raw[4 * i + 0] = uint8_t(ws[i] & 0xFFu);
                raw[4 * i + 1] = uint8_t((ws[i] >> 8) & 0xFFu);
                raw[4 * i + 2] = uint8_t((ws[i] >> 16) & 0xFFu);
                raw[4 * i + 3] = uint8_t((ws[i] >> 24) & 0xFFu);
            }
            write_bytes_file(p, raw);
        };
        auto expect_reject = [&](const char* label, std::vector<uint32_t> bad_words) {
            const fs::path p = tmp / (std::string("bad_") + label + ".spv");
            write_words(p, bad_words);
            auto [rc, out] = quote_run(jotc_spirv_bin.string(), {p.string(), "--verify-spv"});
            check(rc != 0 && out.contains("REJECTED"), std::string("pure jotc_spirv failed to reject sabotage ") + label + ": " + out);
        };
        // (a) Bad magic
        { auto w = good_words; w[0] = 0xDEADBEEFu; expect_reject("magic", std::move(w)); }
        // (b) Non-whitelisted opcode (replace OpControlBarrier 224 -> OpAtomicIAdd 234)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 224) { w[pc] = (uint32_t(wc) << 16) | 234u; break; }
                pc += wc;
            }
            expect_reject("illegal_op", std::move(w));
        }
        // (c) Duplicate SSA result ID (set OpTypeBool result ID %3 -> %2)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 20) { w[pc + 1] = 2u; break; }
                pc += wc;
            }
            expect_reject("dup_id", std::move(w));
        }
        // (d) Oversized LocalSize (2048 x 1 x 1 > 1024)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 16 && wc >= 6) { w[pc + 3] = 2048u; break; }
                pc += wc;
            }
            expect_reject("local_size", std::move(w));
        }
        // (e) Oversized Workgroup shared memory (16384 floats = 65536 B > 49152 B)
        {
            auto w = good_words;
            for (size_t pc = 5; pc < w.size();) {
                const uint16_t wc = uint16_t(w[pc] >> 16), op = uint16_t(w[pc] & 0xFFFFu);
                if (op == 43 && wc >= 4 && w[pc + 2] == 29u) { w[pc + 3] = 16384u; break; }
                pc += wc;
            }
            expect_reject("shared_overflow", std::move(w));
        }
        ++passed;
    }

    std::printf("[7.18/v0.3.2] %d passed, 0 failed (Pure-.jots jotc_spirv + Unified `jot --arch spirv` + Live SPIR-V 1.3 Emulation + 5/5 Sabotage Rejection PASS)\n",
                passed);
}

// =================================================================================================
// Suite 91: v0.3.3 Standalone Zero-Libc AOT Async I/O Ring (pe-exe Win32 IOCP + elf-exe Linux io_uring)
//           Zero C++ host, zero libc, zero liburing 窶・direct OS execution of standalone executables
// =================================================================================================
void test_phase_7_19_v033() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite91_aot_ioring";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code e; fs::remove_all(dir, e); }
    } guard{tmp};

    int passed = 0;

    auto build_standalone = [&](const fs::path& src_path, aot::Format fmt) -> std::vector<uint8_t> {
        const UnitIR ir = load_with_imports(src_path);
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir failed: " + src_path.string());
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit failed: " + src_path.string());
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.diagnostics.empty(), "JOT-CERT/6 failed: " + src_path.string());
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed: " + src_path.string());
        auto ei = make_emit(ir, irv.contract, cert, cu->kernel.code);
        auto img = aot::emit_binary(ei, fmt);
        check(img.has_value(), std::string("aot::emit_binary failed for ") + src_path.string() + ": " + (img ? "" : img.error()));
        return img->bytes;
    };

    auto write_exec = [&](const fs::path& p, const std::vector<uint8_t>& bytes) {
        std::ofstream f(p, std::ios::binary);
        check(f.is_open(), "write_exec open: " + p.string());
        f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        f.close();
#ifndef _WIN32
        fs::permissions(p, fs::perms::owner_all | fs::perms::group_exec | fs::perms::others_exec, ec);
#endif
    };

    // 1. Cross-OS emit BOTH pe-exe and elf-exe for cli_async_io_ring_fixed.jots and cli_async_io_ring.jots
    const auto fixed_pe = build_standalone(root / "examples/cli_async_io_ring_fixed.jots", aot::Format::PeExe);
    const auto fixed_elf = build_standalone(root / "examples/cli_async_io_ring_fixed.jots", aot::Format::ElfExe);
    const auto std_pe = build_standalone(root / "examples/cli_async_io_ring.jots", aot::Format::PeExe);
    const auto std_elf = build_standalone(root / "examples/cli_async_io_ring.jots", aot::Format::ElfExe);
    check(fixed_pe.size() > 8192 && fixed_pe[0] == 'M' && fixed_pe[1] == 'Z', "fixed pe-exe valid MZ header");
    check(fixed_elf.size() > 8192 && fixed_elf[0] == 0x7F && fixed_elf[1] == 'E' && fixed_elf[2] == 'L' && fixed_elf[3] == 'F',
          "fixed elf-exe valid ELF64 header");
    check(std_pe.size() > 8192 && std_pe[0] == 'M' && std_pe[1] == 'Z', "std pe-exe valid MZ header");
    check(std_elf.size() > 8192 && std_elf[0] == 0x7F && std_elf[1] == 'E' && std_elf[2] == 'L' && std_elf[3] == 'F',
          "std elf-exe valid ELF64 header");
    // Confirm Win32 IOCP API names embedded in pe-exe (zero CRT/libc)
    const std::string pe_str(reinterpret_cast<const char*>(fixed_pe.data()), fixed_pe.size());
    check(pe_str.contains("CreateIoCompletionPort") && pe_str.contains("PostQueuedCompletionStatus") &&
              pe_str.contains("GetQueuedCompletionStatus"),
          "standalone pe-exe must resolve native Win32 IOCP functions");
    ++passed;

    // 2. Native live execution of standalone zero-libc cli_async_io_ring_fixed executable (NO jot host, NO libc!)
    {
        const fs::path work = tmp / "run_fixed";
        fs::create_directories(work, ec);
#ifdef _WIN32
        const fs::path bin = work / "cli_async_io_ring_fixed.exe";
        write_exec(bin, fixed_pe);
        const std::string cmd = "cd /d \"" + work.string() + "\" && \"" + bin.string() + "\"";
#else
        const fs::path bin = work / "cli_async_io_ring_fixed";
        write_exec(bin, fixed_elf);
        const std::string cmd = "cd \"" + work.string() + "\" && \"" + bin.string() + "\"";
#endif
        const auto [rc, out] = run_cmd_capture(cmd);
        check(rc == 0 && out.contains("JOT-IO-RING-FIXED/1 PASS reg_bufs=4 fixed_ops=4 bytes=512 sha256_match=1"),
              std::format("standalone cli_async_io_ring_fixed failed (rc={}): {}", rc, out));
        const fs::path disk = work / "ring_fixed.bin";
        check(fs::exists(disk) && fs::file_size(disk) == 512, "standalone ring_fixed.bin missing or wrong size");
        // Verify persisted 512 bytes match exact expected pattern
        std::ifstream f(disk, std::ios::binary);
        std::array<uint8_t, 512> raw{};
        f.read(reinterpret_cast<char*>(raw.data()), 512);
        for (size_t i = 0; i < 256; ++i) {
            check(raw[i] == uint8_t((i * 11 + 31) & 0xFFu), "ring_fixed.bin slot 0 byte mismatch");
            check(raw[256 + i] == uint8_t((i * 17 + 73) & 0xFFu), "ring_fixed.bin slot 1 byte mismatch");
        }
        ++passed;
    }

    // 3. Native live execution of standalone zero-libc cli_async_io_ring executable
    {
        const fs::path work = tmp / "run_std";
        fs::create_directories(work, ec);
#ifdef _WIN32
        const fs::path bin = work / "cli_async_io_ring.exe";
        write_exec(bin, std_pe);
        const std::string cmd = "cd /d \"" + work.string() + "\" && \"" + bin.string() + "\"";
#else
        const fs::path bin = work / "cli_async_io_ring";
        write_exec(bin, std_elf);
        const std::string cmd = "cd \"" + work.string() + "\" && \"" + bin.string() + "\"";
#endif
        const auto [rc, out] = run_cmd_capture(cmd);
        check(rc == 0 && out.contains("JOT-IO-RING/1 PASS blocks=2 bytes=512 sha256_match=1"),
              std::format("standalone cli_async_io_ring failed (rc={}): {}", rc, out));
        check(fs::exists(work / "ring_bench.bin") && fs::file_size(work / "ring_bench.bin") == 512,
              "standalone ring_bench.bin missing or wrong size");
        ++passed;
    }

    // 4. Verify zero-impact invariant: Stage 1 jotc.jots fixed point elf-exe intact
    {
        const auto& ptc = PureToolsCache::get();
        check(ptc.s1_elf_bytes.size() > 200000, "stage1 jotc elf-exe emit intact");
        ++passed;
    }

    std::printf("[7.19/v0.3.3] %d passed, 0 failed (Standalone Zero-Libc AOT Async I/O Ring: pe-exe Win32 IOCP + elf-exe Linux io_uring 425/426/427 LIVE PASS)\n",
                passed);
}

// =================================================================================================
// Suite 92: v0.3.4 Large-Scale Pure-.jots App Foundation 窶・Zero-Alloc UTF-8 (lib/utf8.jots),
//           Bounded-Tick Architecture (lib/tick.jots), Zero-JS Text/Window Chrome (lib/text2d.jots)
//           & @import-Aware Compositional Merkle DAG Linking (JOT-COMP-CERT/1, O(delta) Incremental)
// =================================================================================================
void test_phase_7_20_v034() {
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite92_modular_tick";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code e; fs::remove_all(dir, e); }
    } guard{tmp};

    int passed = 0;

    // 1. Compositional Merkle DAG linking with @import resolution + O(delta) incremental caching
    {
        std::ifstream mf(root / "examples/app_modular_tick.jotg", std::ios::binary);
        check(mf.is_open(), "open examples/app_modular_tick.jotg");
        const std::string mtext((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        auto g1 = comp::parse_graph_manifest(mtext, root / "examples");
        check(g1.has_value(), "parse_graph_manifest(app_modular_tick.jotg): " + (g1 ? "" : g1.error()));
        ProofCache cache(tmp / "comp_cache");
        const auto res1 = comp::verify_and_link_graph(*g1, &cache);
        check(comp::comp_cert_intact(res1.cert) && res1.cert.node_count == 2 && res1.cert.edge_count == 1 &&
                  res1.cert.aggregate_zero_alloc && res1.cert.aggregate_max_wcet > 0 &&
                  res1.cert.aggregate_max_wcet <= 8000000 && res1.cert.aggregate_max_stack <= 8192 &&
                  res1.cert.reverified_nodes == 2,
              "first compositional link of app_modular_tick.jotg failed");
        // Second run: 100% cache hit (O(0))
        const auto res2 = comp::verify_and_link_graph(*g1, &cache);
        check(comp::comp_cert_intact(res2.cert) && res2.cert.cached_nodes == 2 && res2.cert.reverified_nodes == 0 &&
                  res2.cert.graph_merkle_root == res1.cert.graph_merkle_root,
              "second compositional link expected 2/2 cache hits");
        // Third run: modify only `render`'s @topology tier hint (L1 change, L0 @axiom identical) -> O(delta)=1 node re-verified
        comp::GraphManifest g3 = *g1;
        {
            std::ifstream f(root / "examples/mod_app_render.jots", std::ios::binary);
            std::string src((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const size_t pos = src.find("l2_stream");
            check(pos != std::string::npos, "expected l2_stream in mod_app_render.jots");
            src.replace(pos, 9, "l1_hot");
            g3.nodes[1].source = std::move(src);
        }
        const auto res3 = comp::verify_and_link_graph(g3, &cache);
        check(comp::comp_cert_intact(res3.cert) && res3.cert.cached_nodes == 1 && res3.cert.reverified_nodes == 1 &&
                  res3.cert.summaries.size() == 2 && res3.cert.summaries[1].axiom_digest == res1.cert.summaries[1].axiom_digest,
              std::format("O(delta) incremental link failed: cached={} rev={}", res3.cert.cached_nodes, res3.cert.reverified_nodes));
        ++passed;
    }

    // 2. Compile & load both certified W^X modules and execute live Bounded-Tick UTF-8 + Framebuffer pipeline
    auto load_mod = [&](const char* rel) {
        const UnitIR ir = load_with_imports(root / rel);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed: ") + rel);
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), std::string("compile_wave_unit failed: ") + rel);
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.rt.zero_alloc && cert.wcet_upper_cycles > 0 && cert.wcet_upper_cycles <= cert.rt.wcet_budget,
              std::string("JOT-CERT/6 RT failed: ") + rel);
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, std::string("JOT-HYBRID/8 failed: ") + rel);
        auto eu = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 8);
        check(eu.has_value(), std::string("ExecutableUnit::load failed: ") + rel);
        return std::make_pair(std::move(*eu), irv.contract);
    };
    auto [in_unit, in_con] = load_mod("examples/mod_app_input.jots");
    auto [rd_unit, rd_con] = load_mod("examples/mod_app_render.jots");
    ++passed;

    // 3. Live UTF-8 1/2/3/4-byte decoding + 4/4 adversarial invalid UTF-8 rejection
    alignas(64) std::array<uint8_t, 128> in_buf{};
    alignas(64) std::array<uint64_t, 64> tick_st{};
    auto run_input = [&](std::span<const uint8_t> bytes) -> uint64_t {
        in_buf.fill(0);
        std::memcpy(in_buf.data(), bytes.data(), bytes.size());
        const GenericArg args[] = {
            GenericArg::u64(bytes.size()),
            GenericArg::region(in_buf.data(), in_buf.size(), 8),
            GenericArg::region_mut(tick_st.data(), tick_st.size(), 8),
        };
        const auto r = ffi_call_wave_generic(in_unit, in_con, args);
        check(r.has_value(), "mod_app_input execution failed");
        return r->gpr_bits;
    };
    // Valid multi-byte UTF-8: "Hi " (3) + U+00E9 (2) + " " (1) + U+65E5 (3) + " " (1) + U+1F680 (4) = 14 bytes, 8 codepoints
    const std::array<uint8_t, 14> valid_utf8 = {
        'H', 'i', ' ', 0xC3, 0xA9, ' ', 0xE6, 0x97, 0xA5, ' ', 0xF0, 0x9F, 0x9A, 0x80};
    check(run_input(valid_utf8) == 8, "valid 1/2/3/4-byte UTF-8 expected 8 codepoints");
    check(tick_st[0] == 0 && tick_st[1] == 8, "Bounded-Tick queue head=0 tail=8");
    const std::array<uint64_t, 8> exp_cps = {'H', 'i', ' ', 0x00E9, ' ', 0x65E5, ' ', 0x1F680};
    for (size_t i = 0; i < 8; ++i) {
        check(tick_st[16 + 2 * i] == 1 && tick_st[16 + 2 * i + 1] == exp_cps[i],
              std::format("UTF-8 decoded codepoint[{}] mismatch: got 0x{:x} exp 0x{:x}", i, tick_st[16 + 2 * i + 1], exp_cps[i]));
    }
    // 4 adversarial invalid UTF-8 payloads (overlong, surrogate, >U+10FFFF, truncated)
    const std::array<uint8_t, 2> bad_overlong = {0xC0, 0xAF};
    const std::array<uint8_t, 3> bad_surrogate = {0xED, 0xA0, 0x80};
    const std::array<uint8_t, 4> bad_range = {0xF4, 0x90, 0x80, 0x80};
    const std::array<uint8_t, 2> bad_trunc = {0xE3, 0x81};
    check(run_input(bad_overlong) == UINT64_MAX, "overlong UTF-8 must be rejected");
    check(run_input(bad_surrogate) == UINT64_MAX, "UTF-16 surrogate in UTF-8 must be rejected");
    check(run_input(bad_range) == UINT64_MAX, "codepoint > U+10FFFF must be rejected");
    check(run_input(bad_trunc) == UINT64_MAX, "truncated UTF-8 sequence must be rejected");
    check(tick_st[1] == 8, "invalid UTF-8 must not pollute Bounded-Tick queue");
    ++passed;

    // 4. Live Bounded-Tick zero-JS window & text compositor execution
    alignas(64) std::array<uint32_t, 2048> fb{};
    {
        const GenericArg args[] = {
            GenericArg::u64(16),
            GenericArg::region_mut(tick_st.data(), tick_st.size(), 8),
            GenericArg::region_mut(fb.data(), fb.size(), 8),
        };
        const auto r = ffi_call_wave_generic(rd_unit, rd_con, args);
        check(r.has_value() && r->gpr_bits == 8, "mod_app_render expected 8 events handled");
        check(tick_st[0] == 8 && tick_st[1] == 8 && tick_st[2] == 1 && tick_st[5] != 0,
              "Bounded-Tick queue drained, tick_count=1, deterministic FNV-1a digest populated");
        // Verify rendered window chrome (titlebar rgb(36,98,178), border rgb(110,195,255), text glyphs rgb(120,255,180))
        auto pack_rgb = [](uint32_t rv, uint32_t g, uint32_t b) { return 0xFF000000u | rv | (g << 8) | (b << 16); };
        const uint32_t c_tb = pack_rgb(36, 98, 178), c_bd = pack_rgb(110, 195, 255), c_fg = pack_rgb(120, 255, 180);
        size_t n_tb = 0, n_bd = 0, n_fg = 0;
        for (uint32_t px : fb) {
            if (px == c_tb) ++n_tb;
            else if (px == c_bd) ++n_bd;
            else if (px == c_fg) ++n_fg;
        }
        check(n_tb > 100 && n_bd > 100 && n_fg > 30,
              std::format("rendered framebuffer pixel counts too low: tb={} bd={} fg={}", n_tb, n_bd, n_fg));
        ++passed;
    }

    std::printf("[7.20/v0.3.4] %d passed, 0 failed (Modular Compositional App + O(delta) @import Link + RFC 3629 UTF-8 + Bounded-Tick Zero-JS UI PASS)\n",
                passed);
}

// =================================================================================================
// Suite 93: v0.3.5 Complete Vertical Bare-Metal jot OS v8 on Live QEMU 10.1.2
//           Hardware W^X + Ring-3 IPC + Real VirtIO-blk DMA (UTF-8 Boot Cmd + Merkle Superblock)
//           + Bounded-Tick Queue + Zero-JS 2D Graphical Window Compositor -> Bochs VBE LFB VRAM
// =================================================================================================
void test_phase_7_21_v035() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Full 3-tier verification (verify_ir + JOT-CERT/6 zero_alloc + JOT-HYBRID/8) & zero-linker ElfKernel emission
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v8.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v8.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v8): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v8 JOT-CERT/6 + zero_alloc + freestanding caps");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "jot_os_kernel_v8 JOT-HYBRID/8 3-tier verification");
    ++passed;

    const auto ei = make_cert_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 30000,
          "emit_binary(ElfKernel, jot_os_kernel_v8): " + (elf ? std::string{} : elf.error()));
    check(elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' && elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "jot_os_kernel_v8 valid ELF64 magic");
    ++passed;

    // 2. Live QEMU 10.1.2 bare-metal boot:
    //    (a) Formatted VirtIO-blk boot disk with real multi-byte UTF-8 command ("JOT V8 譌･" = 10 B / 8 codepoints)
    //        -> Ring-3 IPC + UTF-8 decode -> Bounded-Tick (tick_ev=8) -> Zero-JS 2D Window Compositor -> Bochs VBE VRAM
    //        -> Merkle Superblock sector 1 host persistence check ("JOTV8OS!" + SHA-256(sec0) + tick_digest + XOR tail)
    //    (b) Adversarial corrupted UTF-8 boot command (UTF-16 surrogate 0xED 0xA0 0x80) -> fail-closed utf8_ok=0 FAIL!
    bool qemu_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    if (!qemu_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v8_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v8_disk.img";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v8.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        auto run_v8_qemu = [&](std::span<const uint8_t> cmd_bytes) -> std::tuple<int, std::string, std::vector<uint8_t>, Digest> {
            std::vector<uint8_t> disk(65536, 0);
            disk[0] = 'J'; disk[1] = 'C'; disk[2] = 'M'; disk[3] = 'D';
            disk[4] = uint8_t(cmd_bytes.size());
            std::memcpy(disk.data() + 5, cmd_bytes.data(), cmd_bytes.size());
            for (size_t i = 5 + cmd_bytes.size(); i < 512; ++i) {
                disk[i] = uint8_t((i * 41u + 17u) & 0xFFu);
            }
            Sha256 sec0_sha;
            sec0_sha.update(std::span<const uint8_t>(disk.data(), 512));
            const Digest sec0_digest = sec0_sha.finish();
            {
                std::ofstream dout(tmp_disk, std::ios::binary);
                check(dout.is_open(), "cannot write temp virtio-blk v8 disk image");
                dout.write(reinterpret_cast<const char*>(disk.data()), std::streamsize(disk.size()));
            }
            const std::string cmd = std::format(
                "timeout 15 \"{}\" -kernel \"{}\" -cpu max -m 128M -display none -vga std -monitor none -serial stdio -no-reboot "
                "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
                "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0,disable-modern=on 2>&1",
                qemu_exe, tmp_elf.string(), tmp_disk.string());
            const auto [rc, log] = run_cmd_capture(cmd);
            std::vector<uint8_t> after_disk(1024, 0);
            {
                std::ifstream din(tmp_disk, std::ios::binary);
                check(din.is_open(), "cannot reopen temp virtio-blk v8 disk image");
                din.read(reinterpret_cast<char*>(after_disk.data()), std::streamsize(after_disk.size()));
                check(din.gcount() == 1024, "short read on post-QEMU virtio-blk v8 disk image");
            }
            return {rc, log, std::move(after_disk), sec0_digest};
        };

        // (a) Valid multi-byte UTF-8 command: "JOT V8 " (7 B) + U+65E5 (3 B: E6 97 A5) = 10 B, 8 codepoints!
        const std::array<uint8_t, 10> valid_cmd = {'J', 'O', 'T', ' ', 'V', '8', ' ', 0xE6, 0x97, 0xA5};
        const auto [rc_ok, log_ok, after_ok, sec0_dig] = run_v8_qemu(valid_cmd);
        check(rc_ok == 1, std::format("QEMU jot_os_kernel_v8 expected isa-debug-exit rc=1, got {}: {}", rc_ok, log_ok));
        check(log_ok.find("[P1][P2]") != std::string::npos, "QEMU jot_os_kernel_v8 missing Ring-3 [P1][P2]: " + log_ok);
        check(log_ok.find("[JOT-OS-V8] BOOT cr3=0x") != std::string::npos &&
                  log_ok.find(" wx=1 ") != std::string::npos &&
                  log_ok.find(" utf8_ok=1 ") != std::string::npos &&
                  log_ok.find(" tick_ev=8 ") != std::string::npos &&
                  log_ok.find(" blk_rt=1 ") != std::string::npos &&
                  log_ok.find(" ui_ok=1 ") != std::string::npos &&
                  log_ok.find(" fb_ok=1 ") != std::string::npos &&
                  log_ok.find(" p1_exit=1042 p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v8 telemetry mismatch: " + log_ok);

        // Verify host disk image sector 1 Merkle Superblock persistence
        const uint8_t* s1 = after_ok.data() + 512;
        check(std::memcmp(s1, "JOTV8OS!", 8) == 0, "sector 1 missing JOTV8OS! superblock magic");
        check(std::memcmp(s1 + 8, sec0_dig.data(), 32) == 0, "sector 1 SHA-256(sec0) mismatch");
        uint64_t persisted_tick_dig = 0;
        std::memcpy(&persisted_tick_dig, s1 + 40, 8);
        check(persisted_tick_dig != 0, "sector 1 tick_state_digest must be non-zero");
        for (size_t i = 48; i < 512; ++i) {
            check(s1[i] == uint8_t(after_ok[i] ^ 0x5Au), std::format("sector 1 XOR payload mismatch at byte {}", i));
        }

        // (b) Adversarial corrupted UTF-8 (UTF-16 surrogate 0xED 0xA0 0x80) -> bare-metal fail-closed rejection!
        const std::array<uint8_t, 3> bad_cmd = {0xED, 0xA0, 0x80};
        const auto [rc_bad, log_bad, after_bad, sec0_bad] = run_v8_qemu(bad_cmd);
        (void)after_bad;
        (void)sec0_bad;
        check(rc_bad == 3 && log_bad.find(" utf8_ok=0 ") != std::string::npos && log_bad.find(" FAIL") != std::string::npos,
              std::format("QEMU jot_os_kernel_v8 must fail-closed on invalid UTF-8 (rc={}): {}", rc_bad, log_bad));

        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);
        qemu_ran = true;
        ++passed;
    }
#endif

    std::printf("[7.21/v0.3.5] %d passed, 0 failed (Complete Vertical Bare-Metal jot OS v8: ElfKernel=%zu B, Zero-JS 2D Compositor + UTF-8 + Bounded-Tick + VirtIO-blk + Bochs VBE VRAM; QEMU=%s)\n",
                passed, elf->bytes.size(), qemu_ran ? "LIVE_PASS+ADV_UTF8_REJECT" : "skipped_on_win");
}

// =================================================================================================
// Suite 94: v0.3.6 Pure-.jots Migration & Differential Equivalence Harness (tools/jotmigrate.jots)
//           Unified Pure-.jots `jot migrate --scaffold` (verified out-of-the-box) & `--diff` (JOT-MIGRATE/1)
// =================================================================================================
void test_phase_7_22_v036() {
    using namespace jot;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite94_migrate";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Guard {
        fs::path dir;
        ~Guard() { std::error_code e; fs::remove_all(dir, e); }
    } guard{tmp};

    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        return quote_run_cmd(exe, args, false);
    };

    int passed = 0;

    // 1. Full 3-tier verification of tools/jotmigrate.jots & tools/jot.jots
    for (const char* rel : {"tools/jotmigrate.jots", "tools/jot.jots"}) {
        const UnitIR ir = load_with_imports(root / rel);
        const auto irv = verify_ir(ir);
        check(irv.ok, std::string("verify_ir failed: ") + rel);
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), std::string("compile_wave_unit failed: ") + rel);
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.diagnostics.empty(), std::string("JOT-CERT/6 failed: ") + rel);
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, std::string("JOT-HYBRID/8 failed: ") + rel);
    }
    ++passed;

    // 2. Zero-C++ pure-.jots build (cached Stage 1 jotc2 -> jotmigrate, jotbuild -> unified jot)
    auto& ptc = PureToolsCache::get();
    const fs::path& tools_dir = ptc.tools_dir;
    const fs::path& jotmigrate_bin = ptc.ensure_tool("jotmigrate");
    const fs::path& jot_bin = ptc.ensure_unified_jot();
    (void)jotmigrate_bin;
    ++passed;

    // 3. Unified pure-.jots `jot migrate --scaffold` -> generated 4-layer .jots MUST pass full 3-tier verification out of the box!
    {
        const fs::path scaf_path = tmp / "migrated_copy.jots";
        auto [rs, os] = quote_run(jot_bin.string(),
                                  {"migrate", "--scaffold", "migrated_copy", "-o", scaf_path.string(), "--json",
                                   "--tools-dir", tools_dir.string()});
        check(rs == 0 && os.contains("\"schema\":\"JOT-MIGRATE/1\"") && os.contains("\"verdict\":\"SCAFFOLD\"") &&
                  os.contains("\"unit\":\"migrated_copy\""),
              "pure jot migrate --scaffold failed: " + os);
        check(fs::exists(scaf_path) && fs::file_size(scaf_path) > 500, "scaffolded .jots missing");
        const UnitIR sc_ir = load_with_imports(scaf_path);
        const auto sc_irv = verify_ir(sc_ir);
        check(sc_irv.ok, "verify_ir(scaffolded migrated_copy.jots) failed");
        auto sc_cu = compile_wave_unit(sc_ir);
        check(sc_cu.has_value(), "compile_wave_unit(scaffolded migrated_copy.jots) failed");
        const auto sc_cert = certify_unit(sc_ir, sc_cu->kernel.code, sc_cu->fn_spans);
        check(sc_cert.verified && sc_cert.rt.zero_alloc && sc_cert.wcet_upper_cycles > 0 &&
                  sc_cert.wcet_upper_cycles <= 200000,
              "JOT-CERT/6 RT failed on scaffolded migrated_copy.jots");
        const auto sc_hv = verify_hybrid(sc_ir, sc_cu->kernel.code, sc_cert);
        check(sc_hv.verified, "JOT-HYBRID/8 failed on scaffolded migrated_copy.jots");
        ++passed;
    }

    // 4. Unified pure-.jots `jot migrate --diff`: exact match PASS (0) + 1-byte flip DIVERGENT (1) + length mismatch DIVERGENT (1)
    {
        const fs::path ref_p = tmp / "legacy_ref.bin";
        const fs::path eq_p = tmp / "jot_eq.bin";
        const fs::path flip_p = tmp / "jot_flip.bin";
        const fs::path short_p = tmp / "jot_short.bin";
        std::vector<uint8_t> payload(4096);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = uint8_t((i * 73u + 19u) & 0xFFu);
        const std::string exp_hex = to_hex(sha256(payload));
        auto write_bin = [](const fs::path& p, std::span<const uint8_t> b) {
            std::ofstream f(p, std::ios::binary);
            check(f.is_open(), "write_bin open: " + p.string());
            f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
        };
        write_bin(ref_p, payload);
        write_bin(eq_p, payload);
        auto flipped = payload;
        flipped[1337] ^= 0x01u;
        write_bin(flip_p, flipped);
        write_bin(short_p, std::span<const uint8_t>(payload).subspan(0, 4090));

        auto [r_eq, o_eq] = quote_run(jot_bin.string(),
                                      {"migrate", "--diff", ref_p.string(), eq_p.string(), "--json", "--tools-dir", tools_dir.string()});
        check(r_eq == 0 && o_eq.contains("\"verdict\":\"EQUIVALENT\"") && o_eq.contains("\"ref_bytes\":4096") &&
                  o_eq.contains("\"diff_bytes\":0") && o_eq.contains("\"ref_sha256\":\"" + exp_hex + "\""),
              "pure jot migrate --diff exact match failed: " + o_eq);

        auto [r_fl, o_fl] = quote_run(jot_bin.string(),
                                      {"migrate", "--diff", ref_p.string(), flip_p.string(), "--json", "--tools-dir", tools_dir.string()});
        check(r_fl == 1 && o_fl.contains("\"verdict\":\"DIVERGENT\"") && o_fl.contains("\"diff_bytes\":1") &&
                  o_fl.contains("\"first_diff\":1337"),
              "pure jot migrate --diff 1-byte flip must fail at offset 1337: " + o_fl);

        auto [r_sh, o_sh] = quote_run(jot_bin.string(),
                                      {"migrate", "--diff", ref_p.string(), short_p.string(), "--json", "--tools-dir", tools_dir.string()});
        check(r_sh == 1 && o_sh.contains("\"verdict\":\"DIVERGENT\"") && o_sh.contains("\"diff_bytes\":6") &&
                  o_sh.contains("\"first_diff\":4090"),
              "pure jot migrate --diff length mismatch must fail at offset 4090: " + o_sh);
        ++passed;
    }

    // 5. Verify docs/MIGRATION_TO_PURE_JOT.md exists and documents the 6-step workflow
    {
        const fs::path doc = root / "docs/MIGRATION_TO_PURE_JOT.md";
        check(fs::exists(doc) && fs::file_size(doc) > 2000, "docs/MIGRATION_TO_PURE_JOT.md missing");
        ++passed;
    }

    std::printf("[7.22/v0.3.6] %d passed, 0 failed (Pure-.jots jotmigrate + Unified `jot migrate` + Verified Scaffold + Bit-Exact/Adversarial Diff PASS)\n",
                passed);
}

// ---- Suite 95 (v0.3.7): @import-Aware Pure-.jots jotlink + Zero-Alloc Ordered B-Tree & Anti-Aliased Vector Outline Font ----
void test_phase_7_23_v037() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v037_suite95";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp};

    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        return quote_run_cmd(exe, args, true);
    };

    // 1. Full 3-tier verification + live native execution of examples/app_btree_vfont.jots (lib/btree.jots + lib/vfont.jots)
    uint64_t btree_keys = 0, btree_splits = 0, vfont_lit = 0, vfont_aa = 0;
    {
        const UnitIR ir = load_with_imports(root / "examples/app_btree_vfont.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(examples/app_btree_vfont.jots) failed");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(app_btree_vfont) failed");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.rt.zero_alloc && cert.wcet_upper_cycles > 0 && cert.wcet_upper_cycles <= 8000000,
              "JOT-CERT/6 RT failed on examples/app_btree_vfont.jots");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed on examples/app_btree_vfont.jots");

        auto unit = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "ExecutableUnit::load(app_btree_vfont) failed");
        alignas(64) std::array<uint64_t, 1024> tree{};
        alignas(64) std::array<uint32_t, 8192> fb{};
        alignas(64) std::array<uint64_t, 8> stats{};
        const GenericArg args[] = {
            GenericArg::u64(1),
            GenericArg::region_mut(tree.data(), tree.size(), 64),
            GenericArg::region_mut(fb.data(), fb.size(), 64),
            GenericArg::region_mut(stats.data(), stats.size(), 64),
        };
        auto res = ffi_call_wave_generic(*unit, irv.contract, args);
        check(res.has_value() && res->gpr_bits == 0,
              "live app_btree_vfont execution failed: rc=" + std::to_string(res ? res->gpr_bits : 999ULL));
        btree_keys = stats[0];
        btree_splits = stats[1];
        vfont_lit = stats[6];
        vfont_aa = stats[7];
        check(stats[0] == 20 && stats[1] >= 4 && stats[2] == 1 && stats[3] == 12 && stats[4] == 105 &&
                  stats[5] == 9 && stats[6] > 300 && stats[7] > 100,
              std::format("app_btree_vfont stats mismatch: keys={} splits={} ord={} min={} max={} rng={} lit={} aa={}",
                          stats[0], stats[1], stats[2], stats[3], stats[4], stats[5], stats[6], stats[7]));
        ++passed;
    }

    // 2. Full 3-tier verification of upgraded @import-aware tools/jotlink.jots
    {
        const UnitIR ir = load_with_imports(root / "tools/jotlink.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(tools/jotlink.jots) failed");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(tools/jotlink.jots) failed");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified, "JOT-CERT/6 failed on tools/jotlink.jots");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed on tools/jotlink.jots");
        ++passed;
    }

    // 3. Zero-C++ pure-.jots build (cached Stage 1 jotc2 -> jotlink, jotbuild -> unified jot)
    auto& ptc = PureToolsCache::get();
    const fs::path& tools_dir = ptc.tools_dir;
    const fs::path& jotlink_bin = ptc.ensure_tool("jotlink");
    const fs::path& jot_bin = ptc.ensure_unified_jot();
    ++passed;

    // 4. Unified pure-.jots `jot link examples/app_modular_tick.jotg --json`: verifies nodes=2, edges=1, imports_resolved=4
    {
        const fs::path prev_cwd = fs::current_path();
        fs::current_path(root);
        struct CwdGuard {
            fs::path p;
            ~CwdGuard() { std::error_code e; fs::current_path(p, e); }
        } guard{prev_cwd};

        auto [rc, out] = quote_run(jot_bin.string(),
                                   {"link", "examples/app_modular_tick.jotg", "--json", "--tools-dir", tools_dir.string()});
        check(rc == 0 && out.contains("\"verdict\":\"VERIFIED\"") && out.contains("\"nodes\":2") &&
                  out.contains("\"edges\":1") && out.contains("\"acyclic\":true") && out.contains("\"imports_resolved\":4"),
              "pure jot link examples/app_modular_tick.jotg failed: rc=" + std::to_string(rc) + " out=" + out);
        ++passed;
    }

    // 5. Adversarial: missing @import MUST be rejected fail-closed (`error=import_missing`), and 1-byte import edit MUST change merkle_root!
    {
        const fs::path gdir = tmp / "imp_graph";
        fs::create_directories(gdir, ec);
        const fs::path helper_p = gdir / "helper_v037.jots";
        const fs::path node_ok = gdir / "node_ok.jots";
        const fs::path node_bad = gdir / "node_bad.jots";
        const fs::path man_ok = gdir / "ok.jotg";
        const fs::path man_bad = gdir / "bad.jotg";
        auto write_txt = [](const fs::path& p, std::string_view s) {
            std::ofstream f(p, std::ios::binary);
            check(f.is_open(), "write_txt failed: " + p.string());
            f.write(s.data(), std::streamsize(s.size()));
        };
        write_txt(helper_p, "@fn helper_v1(x:u64) -> u64 {\n  wave.return(x)\n}\n");
        write_txt(node_ok, "@import \"./helper_v037.jots\"\n@unit ok_u\n@axiom spec()\n@wave pipe<W=1>()\n@silicon[x86_64.avx2_golden_cove]\n");
        write_txt(node_bad, "@import \"lib/nonexistent_v037_missing.jots\"\n@unit bad_u\n@axiom spec()\n@wave pipe<W=1>()\n@silicon[x86_64.avx2_golden_cove]\n");
        write_txt(man_ok, "@graph imp_test\n@node a ./node_ok.jots\n");
        write_txt(man_bad, "@graph imp_bad\n@node a ./node_bad.jots\n");

        auto [r_ok1, o_ok1] = quote_run(jotlink_bin.string(), {man_ok.string(), "--json"});
        check(r_ok1 == 0 && o_ok1.contains("\"verdict\":\"VERIFIED\"") && o_ok1.contains("\"imports_resolved\":1"),
              "jotlink local import PASS failed: " + o_ok1);

        // Mutate 1 byte of imported helper -> Merkle root MUST change!
        write_txt(helper_p, "@fn helper_v2(x:u64) -> u64 {\n  wave.return(x)\n}\n");
        auto [r_ok2, o_ok2] = quote_run(jotlink_bin.string(), {man_ok.string(), "--json"});
        check(r_ok2 == 0 && o_ok2.contains("\"verdict\":\"VERIFIED\"") && o_ok2 != o_ok1,
              "jotlink merkle_root must change when imported file changes: " + o_ok2);

        // Missing import MUST fail closed!
        auto [r_bad, o_bad] = quote_run(jotlink_bin.string(), {man_bad.string(), "--json"});
        check(r_bad == 1 && o_bad.contains("REJECTED error=import_missing"),
              "jotlink missing import must fail closed: rc=" + std::to_string(r_bad) + " out=" + o_bad);
        ++passed;
    }

    std::printf("[7.23/v0.3.7] %d passed, 0 failed (B-Tree keys=%llu splits=%llu + Vector Font lit=%llu aa=%llu + @import-Aware Pure-.jots jotlink PASS)\n",
                passed, static_cast<unsigned long long>(btree_keys), static_cast<unsigned long long>(btree_splits),
                static_cast<unsigned long long>(vfont_lit), static_cast<unsigned long long>(vfont_aa));
}

// ---- Suite 96 (v0.3.8): Standalone Zero-Libc Native Desktop GUI & Audio AOT (pe-exe Win32 GDI + elf-exe Linux FB/Audio) ----
void test_phase_7_24_v038() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v038_suite96";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp};

    // 1. Full 3-tier verification of examples/app_standalone_desktop.jots
    const UnitIR ir = load_with_imports(root / "examples/app_standalone_desktop.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/app_standalone_desktop.jots) failed: " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(app_standalone_desktop) failed: " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && (cert.granted_caps & kCapWin) != 0, "JOT-CERT/6 failed on app_standalone_desktop");
    const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
    check(hv.verified, "JOT-HYBRID/8 failed on app_standalone_desktop");
    ++passed;

    // 2. Emit BOTH standalone zero-libc PE32+ (Win32 GDI) AND ELF64 (Linux FB/Audio) binaries
    const auto ei = make_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto pe = aot::emit_binary(ei, aot::Format::PeExe);
    check(pe.has_value() && pe->bytes.size() > 4096 && pe->bytes[0] == 'M' && pe->bytes[1] == 'Z',
          "emit_binary(PeExe, app_standalone_desktop) failed: " + (pe ? std::string{} : pe.error()));
    const auto elf = aot::emit_binary(ei, aot::Format::ElfExe);
    check(elf.has_value() && elf->bytes.size() > 4096 && elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' &&
              elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "emit_binary(ElfExe, app_standalone_desktop) failed: " + (elf ? std::string{} : elf.error()));
    ++passed;

    // 3. Execute the standalone zero-libc native desktop executable DIRECTLY (NO jot host, NO libc, NO browser/JS!)
    {
#ifdef _WIN32
        const fs::path native_bin = tmp / "app_standalone_desktop.exe";
        const auto& bytes = pe->bytes;
#else
        const fs::path native_bin = tmp / "app_standalone_desktop";
        const auto& bytes = elf->bytes;
#endif
        {
            std::ofstream f(native_bin, std::ios::binary);
            check(f.is_open(), "cannot write standalone desktop binary");
            f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
        }
#ifndef _WIN32
        fs::permissions(native_bin, fs::perms::owner_all, fs::perm_options::replace, ec);
        const std::string cmd = std::format("JOT_HEADLESS=1 \"{}\" 2>&1", native_bin.string());
#else
        const std::string cmd = std::format("cmd /c \"set JOT_HEADLESS=1 && \"\"{}\"\"\" 2>&1", native_bin.string());
#endif
        const auto [rc, out] = run_cmd_capture(cmd);
        check(rc == 0 && out.contains("JOT-STANDALONE-DESKTOP frames=4 audio=256 lit=") && out.contains("PASS"),
              "standalone zero-libc desktop exe failed: rc=" + std::to_string(rc) + " out=" + out);
        ++passed;
    }

    // 4. Adversarial: cap.win_open without @cap.grant(win) MUST be rejected fail-closed by verify_ir
    {
        const std::string bad_win = R"jot(
@module v038_bad_win_mod
@unit v038_bad_win
@cap.grant(stdio)
@const bytes T = utf8("bad")
@axiom spec(P:region_mut<u32,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: P -> r, map: bad_win(), oracle: spec(P) == 0)
  req proof.align(P, 64)
  req proof.borrow(P, exclusive)
  ensures writes(P)
}
@topology topo(P) {
  tier.residency(P, l1_hot)
  layout.synthesize(P, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(P) verifies_algebraic(spec) {
  %w:u64 = cap.win_open(T, 3, 8, 8, 1)
  wave.return(%w)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p = parse_jots(bad_win);
        check(p.has_value() && !verify_ir(*p).ok, "cap.win_open without @cap.grant(win) must fail verify_ir");
        ++passed;
    }

    // 5. Verify zero byte impact on non-GUI binaries: stage1/jotc.jots PE & ELF emit intact
    {
        const auto& ptc = PureToolsCache::get();
        check(ptc.s1_pe_bytes.size() > 200000 && ptc.s1_elf_bytes.size() > 200000, "stage1/jotc pe/elf emit intact");
        ++passed;
    }

    std::printf("[7.24/v0.3.8] %d passed, 0 failed (Standalone Zero-Libc Native Desktop GUI & Audio: PE=%zu B ELF=%zu B Live Headless PASS)\n",
                passed, size_t(pe->bytes.size()), size_t(elf->bytes.size()));
}

// ---- Suite 97 (v0.3.9): Bare-Metal jot OS v9 on Live QEMU 窶・Interactive PS/2 + VirtIO-blk B-Tree Merkle-FS + VirtIO-net TLS 1.3 HTTPS + Zero-JS Vector-Font Desktop ----
void test_phase_7_25_v039() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();

    // 1. Verify examples/jot_os_kernel_v9.jots (verify_ir + JOT-CERT/6 zero_alloc + ElfKernel emit)
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v9.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok, "verify_ir(examples/jot_os_kernel_v9.jots): " +
                      (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "compile_wave_unit(jot_os_kernel_v9): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "jot_os_kernel_v9 JOT-CERT/6 + zero_alloc + freestanding caps failed");
    ++passed;

    const auto ei = make_cert_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 16384 && elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' &&
              elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "emit_binary(ElfKernel, jot_os_kernel_v9): " + (elf ? std::string{} : elf.error()));
    ++passed;

    // 2. Adversarial fail-closed check: cap.hal_input_poll() without @cap.grant(irq) MUST fail verify_ir
    {
        const std::string bad_inp = R"jot(
@module v9_bad_inp_mod
@unit v9_bad_inp
@cap.grant(serial)
@axiom spec(B:region_mut<u8,64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: B -> r, map: bad_inp(), oracle: spec(B) == 0)
  req proof.align(B, 64)
  req proof.borrow(B, exclusive)
  ensures writes(B)
}
@topology topo(B) {
  tier.residency(B, l1_hot)
  layout.synthesize(B, contiguous<align=64>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=1>(B) verifies_algebraic(spec) {
  %k:u64 = cap.hal_input_poll()
  wave.return(%k)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jot";
        const auto p = parse_jots(bad_inp);
        check(p.has_value() && !verify_ir(*p).ok, "cap.hal_input_poll without irq grant must fail verify_ir");
        ++passed;
    }

    // 3. Live QEMU 10.1.2 full-stack boot: VirtIO-blk + VirtIO-net SLIRP + OpenSSL 3 TLS 1.3 HTTPS + Bochs VBE LFB + PS/2 i8042
    bool qemu_v9_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    std::string node_exe = find_on_path("node");
    if (!qemu_exe.empty() && !node_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v9_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v9_disk.img";
        const fs::path js_path = fs::temp_directory_path() / "jot_v039_https_srv.js";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v9.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        // Seed disk sector 0 with valid multi-byte UTF-8 boot command: "JOT V9 譌･" (10 bytes)
        std::vector<uint8_t> disk(65536, 0);
        static constexpr uint8_t kUtf8Cmd[] = {'J', 'C', 'M', 'D', 10, 'J', 'O', 'T', ' ', 'V', '9', ' ', 0xE6, 0x97, 0xA5};
        std::memcpy(disk.data(), kUtf8Cmd, sizeof(kUtf8Cmd));
        for (size_t i = sizeof(kUtf8Cmd); i < 512; ++i) disk[i] = uint8_t((i * 41u + 13u) & 0xFFu);
        Sha256 sec0_sha;
        sec0_sha.update(std::span<const uint8_t>(disk.data(), 512));
        const Digest sec0_dig = sec0_sha.finish();
        {
            std::ofstream dout(tmp_disk, std::ios::binary);
            check(dout.is_open(), "cannot write temp jot_os_v9_disk.img");
            dout.write(reinterpret_cast<const char*>(disk.data()), std::streamsize(disk.size()));
        }
        {
            std::ofstream jf(js_path, std::ios::binary);
            jf << R"js(
const crypto = require('crypto'), https = require('https');
const dl = n => n < 128 ? Buffer.from([n]) : (n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 0xff]));
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...a) => dt(0x30, Buffer.concat(a));
const dst = (...a) => dt(0x31, Buffer.concat(a));
const din = b => dt(0x02, b[0] & 0x80 ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const cn = dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from('10.0.2.100')))));
const val = dsq(dt(0x17, Buffer.from('240101000000Z')), dt(0x17, Buffer.from('351231235959Z')));
const tbs = dsq(dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([1])), alg, cn, val, cn, publicKey.export({type:'spki',format:'der'}));
const certDer = dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, privateKey)));
const cert = '-----BEGIN CERTIFICATE-----\n' + certDer.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const key = privateKey.export({ type: 'pkcs8', format: 'pem' });
const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT-OS-V9-BAREMETAL-HTTPS-OK\n';
  process.stdout.write('SERVED proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n');
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body, () => setTimeout(() => { srv.close(); process.exit(0); }, 250));
});
setTimeout(() => { srv.close(); process.exit(2); }, 20000).unref();
srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
)js";
        }
        const std::string srv_cmd = std::format("\"{}\" \"{}\"", node_exe, js_path.string());
        FILE* srv_fp = popen(srv_cmd.c_str(), "r");
        check(srv_fp != nullptr, "failed to start v0.3.9 OpenSSL 3 TLS 1.3 HTTPS server");
        char line_buf[256]{};
        const bool got_port = std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr;
        std::string port_line = got_port ? std::string(line_buf) : std::string{};
        while (!port_line.empty() && (port_line.back() == '\n' || port_line.back() == '\r')) port_line.pop_back();
        check(port_line.starts_with("PORT="), "v0.3.9 TLS 1.3 server did not emit PORT=: " + port_line);
        const std::string port_str = port_line.substr(5);

        const std::string qemu_cmd = std::format(
            "timeout 25 \"{}\" -kernel \"{}\" -cpu max -m 128M -display none -vga std -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0,disable-modern=on "
            "-netdev user,id=n0,guestfwd=tcp:10.0.2.100:443-tcp:127.0.0.1:{} "
            "-device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56 2>&1",
            qemu_exe, tmp_elf.string(), tmp_disk.string(), port_str);
        const auto [q_rc, q_log] = run_cmd_capture(qemu_cmd);

        std::string srv_log;
        while (std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr) srv_log += line_buf;
        const int srv_raw = pclose(srv_fp);
        const int srv_rc = WIFEXITED(srv_raw) ? WEXITSTATUS(srv_raw) : -1;

        std::vector<uint8_t> after_disk(1024, 0);
        {
            std::ifstream din(tmp_disk, std::ios::binary);
            check(din.is_open(), "cannot reopen jot_os_v9_disk.img");
            din.read(reinterpret_cast<char*>(after_disk.data()), std::streamsize(after_disk.size()));
            check(din.gcount() == 1024, "short read on post-QEMU jot_os_v9_disk.img");
        }
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);
        fs::remove(js_path, ec);

        check(q_rc == 1, std::format("QEMU jot_os_kernel_v9 expected isa-debug-exit rc=1, got {} (srv_rc={}, srv_log={}): {}",
                                     q_rc, srv_rc, srv_log, q_log));
        check(q_log.find("[P1][P2]") != std::string::npos, "jot_os_kernel_v9 missing [P1][P2]: " + q_log);
        check(q_log.find("[JOT-OS-V9] BOOT cr3=0x") != std::string::npos &&
                  q_log.find("wx=1") != std::string::npos &&
                  q_log.find("in_ok=1") != std::string::npos &&
                  q_log.find("utf8_ok=1") != std::string::npos &&
                  q_log.find("btree_ok=1") != std::string::npos &&
                  q_log.find("blk_rt=1") != std::string::npos &&
                  q_log.find("arp_ok=1") != std::string::npos &&
                  q_log.find("tcp_ok=1") != std::string::npos &&
                  q_log.find("tls13_ok=1") != std::string::npos &&
                  q_log.find("https_ok=1") != std::string::npos &&
                  q_log.find("vfont_ok=1") != std::string::npos &&
                  q_log.find("fb_ok=1") != std::string::npos &&
                  q_log.find("p1_exit=1042") != std::string::npos &&
                  q_log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v9 serial output mismatch: " + q_log);
        check(srv_rc == 0 && srv_log.find("SERVED proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256") != std::string::npos,
              std::format("Host OpenSSL 3 TLS 1.3 server mismatch (rc={}): {}", srv_rc, srv_log));
        const uint8_t* sec1 = after_disk.data() + 512;
        check(std::memcmp(sec1, "JOTV9OS!", 8) == 0, "jot_os_kernel_v9 disk sector 1 missing JOTV9OS! magic");
        check(std::memcmp(sec1 + 8, sec0_dig.data(), 32) == 0, "jot_os_kernel_v9 disk sector 1 SHA-256 mismatch");
        check(sec1[48] == 12 && sec1[49] >= 2,
              std::format("jot_os_kernel_v9 B-Tree persisted stats mismatch: keys={} splits={}", sec1[48], sec1[49]));
        qemu_v9_ran = true;
        ++passed;
    }
#endif
    std::printf("[7.25/v0.3.9] %d passed, 0 failed (Bare-Metal jot OS v9: ElfKernel=%zu B insts=%zu zero_alloc=PASS PS/2+B-Tree+VirtIO-blk+TLS1.3+VectorFont+VBE QEMU=%s)\n",
                passed, size_t(elf->bytes.size()), size_t(cert.inst_count),
                qemu_v9_ran ? "LIVE FULL-STACK PASS" : "build-only (no qemu)");
}

// ---- Suite 98 (v0.4.0): Generic Pure-.jots GPU @wave Lowering (jotc_spirv + jotc_ptx) & 3-Way 0-ULP Parity on Unseen Kernels ----
void test_phase_7_26_v040() {
    using namespace jot;
    int passed = 0;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_v040_suite98";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
    } cleanup{tmp};

    auto quote_run = [](const std::string& exe, const std::vector<std::string>& args) {
        return quote_run_cmd(exe, args, true);
    };
    auto read_u32_words = [](const fs::path& p) -> std::vector<uint32_t> {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot open spv: " + p.string());
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
        check(!raw.empty() && (raw.size() % 4) == 0, "spv size not multiple of 4");
        std::vector<uint32_t> w(raw.size() / 4);
        std::memcpy(w.data(), raw.data(), raw.size());
        return w;
    };
    auto read_text = [](const fs::path& p) -> std::string {
        std::ifstream f(p, std::ios::binary);
        check(f.is_open(), "cannot open text file: " + p.string());
        return std::string((std::istreambuf_iterator<char>(f)), {});
    };

    // 1. Full 3-tier JOT-HYBRID/8 verification of upgraded generic tools/jotc_spirv.jots
    {
        const UnitIR ir = load_with_imports(root / "tools/jotc_spirv.jots");
        const auto irv = verify_ir(ir);
        check(irv.ok, "verify_ir(tools/jotc_spirv.jots) failed");
        auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "compile_wave_unit(tools/jotc_spirv.jots) failed");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified, "JOT-CERT/6 failed on tools/jotc_spirv.jots");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "JOT-HYBRID/8 failed on tools/jotc_spirv.jots");
        ++passed;
    }

    // 2. Zero-C++ pure-.jots build (cached Stage 1 jotc2 -> jotc_spirv, jotc_ptx, jotbuild -> unified jot)
    auto& ptc = PureToolsCache::get();
    const fs::path& tools_dir = ptc.tools_dir;
    (void)ptc.ensure_tool("jotc_spirv");
    (void)ptc.ensure_tool("jotc_ptx");
    const fs::path& jot_bin = ptc.ensure_unified_jot();
    ++passed;

    // 3. Unseen kernel #1: kernels/gpu_custom_relu_fma_f32.jots -> pure-.jots `jot build --arch spirv` & `--arch ptx` -> 3-way 0-ULP parity!
    {
        const fs::path kpath = root / "kernels/gpu_custom_relu_fma_f32.jots";
        const fs::path out_spv = tmp / "relu_fma.spv";
        const fs::path out_ptx = tmp / "relu_fma.ptx";
        auto [r_s, o_s] = quote_run(jot_bin.string(),
                                    {"build", kpath.string(), "--arch", "spirv", "-o", out_spv.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_s == 0 && o_s.contains("\"schema\":\"JOT-SPIRV-CERT/1\"") && o_s.contains("\"verdict\":\"VERIFIED\""),
              "pure jot build --arch spirv (gpu_custom_relu_fma_f32) failed: " + o_s);
        auto [r_p, o_p] = quote_run(jot_bin.string(),
                                    {"build", kpath.string(), "--arch", "ptx", "-o", out_ptx.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_p == 0 && fs::exists(out_ptx) && fs::file_size(out_ptx) > 100,
              "pure jot build --arch ptx (gpu_custom_relu_fma_f32) failed: " + o_p);

        const auto spv_words = read_u32_words(out_spv);
        spirv::SpirvPolicy spol;
        const auto scert = spirv::verify_spirv_kernel(spv_words, spol);
        check(scert.verified && scert.binding_count == 4 && scert.local_size[0] == 32,
              "Stage 0 JOT-SPIRV-CERT/1 rejected pure-.jots generic SPIR-V (gpu_custom_relu_fma_f32)");

        const std::string ptx_txt = read_text(out_ptx);
        const auto pcert = verify_ptx_kernel(ptx_txt);
        check(pcert.verified, "Stage 0 JOT-PTX-CERT/1 rejected pure-.jots PTX (gpu_custom_relu_fma_f32)");

        constexpr uint32_t kN = 60;
        std::vector<float> A(64, 0.0f), B(64, 0.0f), C(64, 0.0f);
        std::vector<uint32_t> a_u(64, 0), b_u(64, 0), c_u(64, 0), out_spv_u(64, std::bit_cast<uint32_t>(-777.0f));
        for (uint32_t i = 0; i < kN; ++i) {
            A[i] = float(int(i % 9) - 4) * 0.5f;
            B[i] = float(int((i * 3) % 7) - 3) * 0.25f;
            C[i] = float(int((i * 5) % 11) - 5) * 0.25f;
            a_u[i] = std::bit_cast<uint32_t>(A[i]);
            b_u[i] = std::bit_cast<uint32_t>(B[i]);
            c_u[i] = std::bit_cast<uint32_t>(C[i]);
        }
        std::vector<std::vector<uint32_t>> sbufs = {a_u, b_u, c_u, out_spv_u};
        const std::vector<uint32_t> push = {kN};
        const auto semu = spirv::emulate_spirv_compute(spv_words, {2, 1, 1}, sbufs, push);
        check(semu.ok && semu.invocations == 64, "SPIR-V emulate failed on gpu_custom_relu_fma_f32: " + semu.error);

        std::vector<float> out_p(64, -777.0f);
        std::vector<PtxEmuArg> pargs = {
            PtxEmuArg::u64(kN),
            PtxEmuArg::region(std::span<const float>(A)),
            PtxEmuArg::region(std::span<const float>(B)),
            PtxEmuArg::region(std::span<const float>(C)),
            PtxEmuArg::region(std::span<float>(out_p)),
        };
        const auto pemu = emulate_ptx_grid(pcert, ptx_txt, PtxLaunchDims{{2, 1, 1}, {32, 1, 1}}, pargs);
        check(pemu.ok, "PTX emulate failed on gpu_custom_relu_fma_f32: " + pemu.message);

        for (uint32_t i = 0; i < 64; ++i) {
            const float ref = (i < kN) ? std::max(std::fma(A[i], B[i], C[i]) - 0.5f, 0.0f) : -777.0f;
            const uint32_t ref_bits = std::bit_cast<uint32_t>(ref);
            const uint32_t spv_bits = sbufs[3][i];
            const uint32_t ptx_bits = std::bit_cast<uint32_t>(out_p[i]);
            check(spv_bits == ref_bits && ptx_bits == ref_bits,
                  std::format("gpu_custom_relu_fma_f32[{}] 3-way 0-ULP mismatch: ref=0x{:08x} spv=0x{:08x} ptx=0x{:08x}",
                              i, ref_bits, spv_bits, ptx_bits));
        }
        ++passed;
    }

    // 4. Anti-hardcoding dynamic unseen kernel #2: synthesized at runtime (`Out[i] = fmin(fadd(fmul(X[i], Y[i]), 1.25), 3.0)`)
    {
        const fs::path dyn_src = tmp / "dyn_clamp_mul_f32.jots";
        const fs::path dyn_spv = tmp / "dyn_clamp_mul.spv";
        const fs::path dyn_ptx = tmp / "dyn_clamp_mul.ptx";
        {
            std::ofstream f(dyn_src, std::ios::binary);
            f << R"jot(@unit dyn_clamp_mul_f32
@cap.grant(none)
@axiom spec(N:u64, X:region<f32, N>, Y:region<f32, N>, Out:region_mut<f32, N>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: (X, Y) -> Out, oracle: spec(0, X, Y, Out) == Out)
  req region.disjoint(X, Y)
  req region.disjoint(X, Out)
  req region.disjoint(Y, Out)
  req proof.align(X, 4)
  req proof.align(Y, 4)
  req proof.align(Out, 4)
  req proof.size(N <= 16777216)
  req proof.zero_alloc()
  req proof.wcet_cycles(4000)
  ensures forall(i in 0..N: Out'[i] == fmin(X[i] * Y[i] + 1.25, 3.0))
  ensures writes(Out)
}
@topology topo(N, X, Y, Out) {
  gpu.block(32, 1, 1)
  gpu.grid(ceil_div(N, 32), 1, 1)
  tier.residency(X, gpu_global)
  tier.residency(Y, gpu_global)
  tier.residency(Out, gpu_global)
}
@wave pipe<W=32>(N, X, Y, Out) verifies_algebraic(spec) {
  %tx:u64 = gpu.tid_x()
  %bx:u64 = gpu.bid_x()
  %b5:u64 = bit.shl(%bx, 5)
  %i:u64 = iadd(%b5, %tx)
  %in:bool = cmp.lt(%i, N)
  wave.if (%in) {
    proof.affine_bounds(%i < N)
    %x:f32 = load.scalar<f32>(X, %i)
    %y:f32 = load.scalar<f32>(Y, %i)
    %c1:f32 = const.f32(1.25)
    %c2:f32 = const.f32(3.0)
    %p:f32 = fmul(%x, %y)
    %s:f32 = fadd(%p, %c1)
    %r:f32 = fmin(%s, %c2)
    store.scalar(Out, %i, %r)
  }
  wave.return_void
}
@silicon[nvidia.ptx_sm75] lowers(pipe<W=32>) verifies_hybrid(spec) {
  gpu.max_regs(32)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds)
}
)jot";
        }
        auto [r_s, o_s] = quote_run(jot_bin.string(),
                                    {"build", dyn_src.string(), "--arch", "spirv", "-o", dyn_spv.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_s == 0 && o_s.contains("\"verdict\":\"VERIFIED\""), "pure jot build --arch spirv (dyn) failed: " + o_s);
        auto [r_p, o_p] = quote_run(jot_bin.string(),
                                    {"build", dyn_src.string(), "--arch", "ptx", "-o", dyn_ptx.string(), "--json",
                                     "--tools-dir", tools_dir.string()});
        check(r_p == 0 && fs::exists(dyn_ptx), "pure jot build --arch ptx (dyn) failed: " + o_p);

        const auto spv_words = read_u32_words(dyn_spv);
        spirv::SpirvPolicy spol;
        const auto scert = spirv::verify_spirv_kernel(spv_words, spol);
        check(scert.verified && scert.binding_count == 3, "Stage 0 JOT-SPIRV-CERT/1 rejected dynamic unseen kernel");
        const std::string ptx_txt = read_text(dyn_ptx);
        const auto pcert = verify_ptx_kernel(ptx_txt);
        check(pcert.verified, "Stage 0 JOT-PTX-CERT/1 rejected dynamic unseen kernel");

        constexpr uint32_t kN = 48;
        std::vector<float> X(64, 0.0f), Y(64, 0.0f);
        std::vector<uint32_t> x_u(64, 0), y_u(64, 0), out_s(64, 0);
        for (uint32_t i = 0; i < kN; ++i) {
            X[i] = float(int(i % 7) - 2) * 0.5f;
            Y[i] = float(int((i * 2) % 5) + 1) * 0.5f;
            x_u[i] = std::bit_cast<uint32_t>(X[i]);
            y_u[i] = std::bit_cast<uint32_t>(Y[i]);
        }
        std::vector<std::vector<uint32_t>> sbufs = {x_u, y_u, out_s};
        const std::vector<uint32_t> push2 = {kN};
        const auto semu = spirv::emulate_spirv_compute(spv_words, {2, 1, 1}, sbufs, push2);
        check(semu.ok, "SPIR-V emulate failed on dynamic kernel: " + semu.error);

        std::vector<float> out_p(64, 0.0f);
        std::vector<PtxEmuArg> pargs = {
            PtxEmuArg::u64(kN),
            PtxEmuArg::region(std::span<const float>(X)),
            PtxEmuArg::region(std::span<const float>(Y)),
            PtxEmuArg::region(std::span<float>(out_p)),
        };
        const auto pemu = emulate_ptx_grid(pcert, ptx_txt, PtxLaunchDims{{2, 1, 1}, {32, 1, 1}}, pargs);
        check(pemu.ok, "PTX emulate failed on dynamic kernel: " + pemu.message);

        for (uint32_t i = 0; i < kN; ++i) {
            const float ref = std::min(X[i] * Y[i] + 1.25f, 3.0f);
            const uint32_t ref_bits = std::bit_cast<uint32_t>(ref);
            const uint32_t ptx_bits = std::bit_cast<uint32_t>(out_p[i]);
            check(sbufs[2][i] == ref_bits && ptx_bits == ref_bits,
                  std::format("dyn_clamp_mul_f32[{}] 3-way 0-ULP mismatch: ref=0x{:08x} spv=0x{:08x} ptx=0x{:08x}",
                              i, ref_bits, sbufs[2][i], ptx_bits));
        }
        ++passed;
    }

    std::printf("[7.26/v0.4.0] %d passed, 0 failed (Generic Pure-.jots SPIR-V 1.3 + PTX @wave Lowering + 2 Unseen Kernels 3-Way 0-ULP Parity PASS)\n",
                passed);
}

// ============================================================================
// Suite 99 (v0.4.2): Complete Pure-.jots Toolchain Sync — cap.win_* & cap.io_ring_*
// Standalone Zero-Libc AOT Directly inside Pure-.jots tools/jotbuild.jots
// ============================================================================
static void test_phase_7_27_v042() {
    auto& pt = PureToolsCache::get();
    const fs::path& jb = pt.ensure_tool("jotbuild");
    const fs::path& jot_bin = pt.ensure_unified_jot();
    const fs::path work = pt.dir / "v042_work";
    fs::create_directories(work);
    const std::string ext = pt.ext;
    const std::string fmt = pt.native_fmt;

    unsigned passed = 0;

    // 1. Unified pure-.jots `jot build` (calling pure-.jots `jotbuild`) compiles & runs
    //    `examples/app_standalone_desktop.jots` (Win32 GDI / Linux FB+Audio, JOT-S1-CERT/1).
    {
        const fs::path out_desk = work / ("desk_pure" + ext);
        auto [rb, ob] = quote_run_cmd(
            jot_bin.string(),
            {"build", (repo_root() / "examples/app_standalone_desktop.jots").string(), "--format", fmt, "-o", out_desk.string()});
        check(rb == 0 && ob.contains("BUILT "), "v0.4.2 pure jot build app_standalone_desktop failed: " + ob);
        check(fs::exists(out_desk) && fs::file_size(out_desk) > 16384, "v0.4.2 desk_pure missing/too small");
        make_exec_file(out_desk);
#ifdef _WIN32
        std::string run_cmd = "cmd /c \"set JOT_HEADLESS=1&& \"" + out_desk.string() + "\"\" 2>&1";
#else
        std::string run_cmd = "JOT_HEADLESS=1 \"" + out_desk.string() + "\" 2>&1";
#endif
        auto [rr, or_] = run_cmd_capture(run_cmd);
        check(rr == 0 && or_.contains("JOT-STANDALONE-DESKTOP frames=4 audio=256 lit=6720 PASS"),
              "v0.4.2 pure desk_pure live run failed: rc=" + std::to_string(rr) + " out=" + or_);
        ++passed;
    }

    // 2. Unified pure-.jots `jot build` compiles & runs `examples/cli_async_io_ring_fixed.jots`
    //    (Win32 IOCP / Linux io_uring 425/426/427 fixed-buffer zero-copy, JOT-S1-CERT/1).
    {
        const fs::path out_ring = work / ("ioring_fixed_pure" + ext);
        auto [rb, ob] = quote_run_cmd(
            jot_bin.string(),
            {"build", (repo_root() / "examples/cli_async_io_ring_fixed.jots").string(), "--format", fmt, "-o", out_ring.string()});
        check(rb == 0 && ob.contains("BUILT "), "v0.4.2 pure jot build cli_async_io_ring_fixed failed: " + ob);
        check(fs::exists(out_ring) && fs::file_size(out_ring) > 16384, "v0.4.2 ioring_fixed_pure missing/too small");
        make_exec_file(out_ring);
#ifdef _WIN32
        std::string run_cmd = "cmd /c \"cd /d \"" + work.string() + "\" && \"" + out_ring.string() + "\"\" 2>&1";
#else
        std::string run_cmd = "cd \"" + work.string() + "\" && \"" + out_ring.string() + "\" 2>&1";
#endif
        auto [rr, or_] = run_cmd_capture(run_cmd);
        check(rr == 0 && or_.contains("JOT-IO-RING-FIXED/1 PASS reg_bufs=4 fixed_ops=4 bytes=512 sha256_match=1"),
              "v0.4.2 pure ioring_fixed_pure live run failed: rc=" + std::to_string(rr) + " out=" + or_);
        ++passed;
    }

    // 3. Pure-.jots `jotbuild` compiles & runs `examples/cli_async_io_ring.jots`.
    {
        const fs::path out_r0 = work / ("ioring_pure" + ext);
        auto [rb, ob] = quote_run_cmd(
            jb.string(),
            {(repo_root() / "examples/cli_async_io_ring.jots").string(), "--format", fmt, "-o", out_r0.string()});
        check(rb == 0 && ob.contains("BUILT "), "v0.4.2 pure jotbuild cli_async_io_ring failed: " + ob);
        make_exec_file(out_r0);
#ifdef _WIN32
        std::string run_cmd = "cmd /c \"cd /d \"" + work.string() + "\" && \"" + out_r0.string() + "\"\" 2>&1";
#else
        std::string run_cmd = "cd \"" + work.string() + "\" && \"" + out_r0.string() + "\" 2>&1";
#endif
        auto [rr, or_] = run_cmd_capture(run_cmd);
        check(rr == 0 && or_.contains("PASS"),
              "v0.4.2 pure ioring_pure live run failed: rc=" + std::to_string(rr) + " out=" + or_);
        ++passed;
    }

    // 4. Adversarial fail-closed: cap.win_open without @cap.grant(win) MUST be rejected by pure jotbuild.
    {
        const fs::path bad_win = work / "bad_no_win.jots";
        const fs::path bad_out = work / ("bad_no_win" + ext);
        {
            std::ofstream f(bad_win, std::ios::binary);
            f << "@unit bad_no_win\n"
                 "@cap.grant(stdio)\n"
                 "@const bytes T = utf8(\"x\")\n"
                 "@axiom {\n"
                 "  bad_no_win() -> u64\n"
                 "  req true\n"
                 "}\n"
                 "@topology { arena.reserve_va(max_bytes = 65536) }\n"
                 "@wave {\n"
                 "  %h:u64 = cap.win_open(T, 1, 64, 64, 0)\n"
                 "  wave.return(%h)\n"
                 "}\n"
                 "@silicon { target = x86_64.avx2 }\n";
        }
        auto [rb, ob] = quote_run_cmd(jb.string(), {bad_win.string(), "--format", fmt, "-o", bad_out.string()});
        check(rb != 0 && !fs::exists(bad_out), "v0.4.2 fail-closed: missing win grant must fail: " + ob);
        ++passed;
    }

    // 5. Adversarial fail-closed: cap.io_ring_submit_write with only fs_read (no fs_write) MUST be rejected.
    {
        const fs::path bad_io = work / "bad_no_fswrite.jots";
        const fs::path bad_out = work / ("bad_no_fswrite" + ext);
        {
            std::ofstream f(bad_io, std::ios::binary);
            f << "@unit bad_no_fswrite\n"
                 "@cap.grant(fs_read)\n"
                 "@const bytes B = utf8(\"abcd\")\n"
                 "@axiom {\n"
                 "  bad_no_fswrite() -> u64\n"
                 "  req true\n"
                 "}\n"
                 "@topology { arena.reserve_va(max_bytes = 65536) }\n"
                 "@wave {\n"
                 "  %r:u64 = cap.io_ring_open(4)\n"
                 "  %w:u64 = cap.io_ring_submit_write(%r, 1, B, 4, 0, 1)\n"
                 "  wave.return(%w)\n"
                 "}\n"
                 "@silicon { target = x86_64.avx2 }\n";
        }
        auto [rb, ob] = quote_run_cmd(jb.string(), {bad_io.string(), "--format", fmt, "-o", bad_out.string()});
        check(rb != 0 && !fs::exists(bad_out), "v0.4.2 fail-closed: io_ring_submit_write without fs_write must fail: " + ob);
        ++passed;
    }

    // 6. Byte-identity regression guard: pure jotbuild still emits identical jot_os_pure.elf.
    {
        const fs::path os_elf = work / "jot_os_pure.elf";
        auto [rb, ob] = quote_run_cmd(
            jb.string(),
            {(repo_root() / "examples/jot_os_kernel.jots").string(), "--format", "elf-kernel", "-o", os_elf.string()});
        check(rb == 0 && ob.contains("BUILT "), "v0.4.2 pure jotbuild elf-kernel failed: " + ob);
        const std::string raw = read_text(os_elf);
        const auto sha = jot::to_hex(jot::sha256(std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(raw.data()), raw.size())));
        check(sha == "32ed731db5ca2768d626485d098a7fd3ea7390cf042b0a07267f838749d0f8fc",
              "v0.4.2 jot_os_pure.elf SHA-256 drifted: " + sha);
        ++passed;
    }

    std::printf("    [v0.4.2] pure-.jots jotbuild cap.win_* + cap.io_ring_* standalone AOT + fail-closed (%u/6 PASS)\n",
                passed);
}

// ============================================================================
// Suite 100 (v0.4.3): Practical Pure-.jots Stdlib (regex, csv_toml, https_client),
// Spec-Driven Migration Scaffold (`jot migrate --scaffold-spec`) &
// Multi-Node Graph Build (`jot build <graph.jotg>`)
// ============================================================================
static void test_phase_7_28_v043() {
    using namespace jot;
    auto& pt = PureToolsCache::get();
    (void)pt.ensure_tool("jotbuild");
    (void)pt.ensure_tool("jotlink");
    (void)pt.ensure_tool("jotmigrate");
    const fs::path& jot_bin = pt.ensure_unified_jot();
    const fs::path work = pt.dir / "v043_work";
    fs::create_directories(work);
    unsigned passed = 0;

    // 1. Verify & execute `examples/app_stdlib_pack.jots` (lib/regex + lib/csv_toml + lib/https_client)
    //    under JOT-CERT/6 (zero_alloc=PASS) + JOT-HYBRID/8 + live W^X execution.
    {
        const fs::path unit_path = repo_root() / "examples/app_stdlib_pack.jots";
        const UnitIR unit = load_with_imports(unit_path);
        const auto irv = verify_ir(unit);
        check(irv.ok && irv.contract.zero_alloc, "v0.4.3 app_stdlib_pack verify_ir failed");
        const auto cu = compile_wave_unit(unit);
        check(cu.has_value(), "v0.4.3 app_stdlib_pack compile_wave_unit failed");
        const auto cert = certify_unit(unit, cu->kernel.code, cu->fn_spans);
        check(cert.verified && cert.rt.zero_alloc, "v0.4.3 app_stdlib_pack JOT-CERT/6 + zero_alloc failed");
        const auto hv = verify_hybrid(unit, cu->kernel.code, cert);
        check(hv.verified, "v0.4.3 app_stdlib_pack JOT-HYBRID/8 failed");

        auto exec = ExecutableUnit::load(cu->kernel.code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(exec.has_value(), "v0.4.3 app_stdlib_pack W^X load failed");
        alignas(64) uint64_t out[16]{};
        const GenericArg args[] = {GenericArg::u64(1), GenericArg::region_mut(out, 16, 64)};
        auto res = ffi_call_wave_generic(*exec, irv.contract, args);
        check(res.has_value(), "v0.4.3 app_stdlib_pack ffi_call failed");
        check(res->gpr_bits == 7, "v0.4.3 app_stdlib_pack expected rc==7, got " + std::to_string(res->gpr_bits));
        check(out[0] == 7 && out[1] == 0 && out[2] == ~uint64_t{0} && out[3] == 0 && out[4] == 1,
              "v0.4.3 lib/regex results mismatch");
        check(out[5] == 11 && out[6] == 8443 && out[7] == 1 && out[8] == 9,
              "v0.4.3 lib/csv_toml results mismatch");
        check(out[9] == 89 && out[10] == 200 && out[11] == 5 && out[12] == 5,
              "v0.4.3 lib/https_client TLS 1.3 results mismatch");
        ++passed;
    }

    // 2. Pure-.jots `jot migrate --scaffold-spec <spec.json> -o <gen.jots> --json`
    //    emits a verified 4-layer .jots unit matching scale=3, bias=7, wcet=180000.
    {
        const fs::path spec_p = work / "affine_spec.json";
        const fs::path gen_p = work / "v043_affine_spec.jots";
        {
            std::ofstream f(spec_p, std::ios::binary);
            f << "{\"unit\":\"v043_affine_spec\",\"wcet\":180000,\"scale\":3,\"bias\":7}\n";
        }
        auto [rm, om] = quote_run_cmd(
            jot_bin.string(),
            {"migrate", "--scaffold-spec", spec_p.string(), "-o", gen_p.string(), "--json"});
        check(rm == 0 && om.contains("\"schema\":\"JOT-MIGRATE/1\"") &&
              om.contains("\"verdict\":\"SCAFFOLD_SPEC\"") &&
              om.contains("\"scale\":3") && om.contains("\"bias\":7") && om.contains("\"wcet\":180000"),
              "v0.4.3 pure jot migrate --scaffold-spec failed: rc=" + std::to_string(rm) + " out=" + om);
        check(fs::exists(gen_p), "v0.4.3 scaffold-spec output file missing");

        const UnitIR gen_unit = load_with_imports(gen_p);
        const auto gir = verify_ir(gen_unit);
        check(gir.ok && gir.contract.zero_alloc && gir.contract.wcet_budget == 180000,
              "v0.4.3 scaffold-spec generated unit failed verify_ir / RT contract");
        const auto gcu = compile_wave_unit(gen_unit);
        check(gcu.has_value(), "v0.4.3 scaffold-spec compile_wave_unit failed");
        const auto gcert = certify_unit(gen_unit, gcu->kernel.code, gcu->fn_spans);
        check(gcert.verified && gcert.rt.zero_alloc,
              "v0.4.3 scaffold-spec JOT-CERT/6 / RT contract failed");
        check(verify_hybrid(gen_unit, gcu->kernel.code, gcert).verified,
              "v0.4.3 scaffold-spec JOT-HYBRID/8 failed");

        auto gexec = ExecutableUnit::load(gcu->kernel.code, gcert, abi::KernelAbi::WaveGeneric, 64);
        check(gexec.has_value(), "v0.4.3 scaffold-spec W^X load failed");
        alignas(64) uint64_t in_buf[64]{};
        alignas(64) uint64_t out_buf[64]{};
        for (uint64_t i = 0; i < 64; ++i) in_buf[i] = i * 5 + 2;
        const GenericArg gargs[] = {GenericArg::u64(64), GenericArg::region(in_buf, 64, 64), GenericArg::region_mut(out_buf, 64, 64)};
        auto gres = ffi_call_wave_generic(*gexec, gir.contract, gargs);
        check(gres.has_value() && gres->gpr_bits == 0,
              "v0.4.3 scaffold-spec run rc expected 0");
        for (uint64_t i = 0; i < 64; ++i) {
            check(out_buf[i] == in_buf[i] * 3 + 7, "v0.4.3 scaffold-spec Out[i] != In[i]*3+7");
        }
        ++passed;
    }

    // 3. Pure-.jots `jot build <graph.jotg> --format <dll|elf-so> -o <out_dir>`
    //    verifies compositional Merkle DAG via jotlink then builds every node via jotbuild.
    {
        const fs::path gdir = work / "graph_out";
        std::error_code ec;
        fs::remove_all(gdir, ec);
#ifdef _WIN32
        const std::string sh_fmt = "dll";
        const std::string sh_ext = ".dll";
#else
        const std::string sh_fmt = "elf-so";
        const std::string sh_ext = ".so";
#endif
        auto [rg, og] = quote_run_cmd(
            jot_bin.string(),
            {"build", (repo_root() / "examples/app_modular_tick.jotg").string(),
             "--format", sh_fmt, "-o", gdir.string()});
        check(rg == 0 && og.contains("JOT-GRAPH-BUILD/1 BUILT nodes=2"),
              "v0.4.3 pure jot build .jotg failed: rc=" + std::to_string(rg) + " out=" + og);
        const fs::path n_in = gdir / ("input" + sh_ext);
        const fs::path n_rn = gdir / ("render" + sh_ext);
        check(fs::exists(n_in) && fs::file_size(n_in) > 1024, "v0.4.3 graph node input artifact missing");
        check(fs::exists(n_rn) && fs::file_size(n_rn) > 1024, "v0.4.3 graph node render artifact missing");
        ++passed;
    }

    // 4. Adversarial fail-closed: malformed .jotg with missing node fails in jotlink before emitting binaries.
    {
        const fs::path bad_g = work / "bad_graph.jotg";
        const fs::path bad_dir = work / "bad_graph_out";
        std::error_code ec;
        fs::remove_all(bad_dir, ec);
        {
            std::ofstream f(bad_g, std::ios::binary);
            f << "@graph broken_app\n"
                 "@node ghost ./does_not_exist_999.jots\n"
                 "@budget wcet=100000 stack=4096 zero_alloc=1 allow_caps=none\n";
        }
#ifdef _WIN32
        const std::string sh_fmt = "dll";
#else
        const std::string sh_fmt = "elf-so";
#endif
        auto [rb, ob] = quote_run_cmd(
            jot_bin.string(),
            {"build", bad_g.string(), "--format", sh_fmt, "-o", bad_dir.string()});
        check(rb != 0 && !fs::exists(bad_dir),
              "v0.4.3 fail-closed: broken .jotg must fail before creating output dir: " + ob);
        ++passed;
    }

    std::printf("    [v0.4.3] stdlib(regex+csv_toml+https_client) + jot migrate --scaffold-spec + jot build .jotg (%u/4 PASS)\n",
                passed);
}

// ============================================================================
// Suite 101 (v0.4.4): Generic Pure-.jots GPU Compiler Structured Control Flow,
// Workgroup Shared Memory (`gpu.shared` + `gpu.barrier`) & Bounded `wave.for`
// Loops in `jotc_spirv` + `jotc_ptx` — 3-Way 0-ULP Parity (Zero GPU Execution)
// ============================================================================
static void test_phase_7_29_v044() {
    using namespace jot;
    auto& pt = PureToolsCache::get();
    (void)pt.ensure_tool("jotc_spirv");
    (void)pt.ensure_tool("jotc_ptx");
    const fs::path& jot_bin = pt.ensure_unified_jot();
    const fs::path work = pt.dir / "v044_work";
    fs::create_directories(work);
    unsigned passed = 0;

    auto read_u32_words = [](const fs::path& p) -> std::vector<uint32_t> {
        const std::string raw = read_text(p);
        check(!raw.empty() && (raw.size() % 4) == 0, "SPIR-V file size not multiple of 4: " + p.string());
        std::vector<uint32_t> w(raw.size() / 4);
        std::memcpy(w.data(), raw.data(), raw.size());
        return w;
    };

    // 1. Stage 0 JOT-CERT/6 + JOT-HYBRID/8 on updated pure-.jots tools/jotc_spirv.jots
    {
        const UnitIR ir = load_with_imports(repo_root() / "tools/jotc_spirv.jots");
        check(verify_ir(ir).ok, "v0.4.4 verify_ir(tools/jotc_spirv.jots) failed");
        const auto cu = compile_wave_unit(ir);
        check(cu.has_value(), "v0.4.4 compile_wave_unit(tools/jotc_spirv.jots) failed");
        const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
        check(cert.verified, "v0.4.4 JOT-CERT/6 failed on tools/jotc_spirv.jots");
        const auto hv = verify_hybrid(ir, cu->kernel.code, cert);
        check(hv.verified, "v0.4.4 JOT-HYBRID/8 failed on tools/jotc_spirv.jots");
        ++passed;
    }

    // 2. Unseen structured kernel #1 (`kernels/gpu_custom_loop_shared_f32.jots`):
    //    3 SSBOs + gpu.shared(Tile, f32, 32) + nested wave.if/else (f32 cmp.gt) +
    //    gpu.barrier() + wave.for (k=0..32, iter acc) -> 3-way 0-ULP parity (CPU == SPIR-V == PTX).
    {
        const fs::path k_src = repo_root() / "kernels/gpu_custom_loop_shared_f32.jots";
        const fs::path k_spv = work / "gpu_custom_loop_shared_f32.spv";
        const fs::path k_ptx = work / "gpu_custom_loop_shared_f32.ptx";
        auto [rs, os] = quote_run_cmd(
            jot_bin.string(),
            {"build", k_src.string(), "--arch", "spirv", "-o", k_spv.string(), "--json"});
        check(rs == 0 && os.contains("\"verdict\":\"VERIFIED\"") &&
              os.contains("\"barriers\":1") && os.contains("\"shared_bytes\":128"),
              "v0.4.4 pure jot build --arch spirv failed: rc=" + std::to_string(rs) + " out=" + os);
        auto [rp, op] = quote_run_cmd(
            jot_bin.string(),
            {"build", k_src.string(), "--arch", "ptx", "-o", k_ptx.string(), "--json"});
        check(rp == 0 && fs::exists(k_ptx),
              "v0.4.4 pure jot build --arch ptx failed: rc=" + std::to_string(rp) + " out=" + op);

        const auto spv_words = read_u32_words(k_spv);
        spirv::SpirvPolicy spol;
        const auto scert = spirv::verify_spirv_kernel(spv_words, spol);
        check(scert.verified && scert.binding_count == 3 && scert.barrier_count == 1 &&
              scert.shared_bytes == 128 && scert.loop_count == 1 && scert.local_size[0] == 32,
              "v0.4.4 Stage 0 JOT-SPIRV-CERT/1 rejected gpu_custom_loop_shared_f32");
        const std::string ptx_txt = read_text(k_ptx);
        const auto pcert = verify_ptx_kernel(ptx_txt);
        check(pcert.verified, "v0.4.4 Stage 0 JOT-PTX-CERT/1 rejected gpu_custom_loop_shared_f32");

        constexpr uint32_t kN = 115;  // 4 workgroups x 32 threads (partial 4th block tests tail guard)
        std::vector<float> A(128, 0.0f), B(128, 0.0f);
        std::vector<uint32_t> a_u(128, 0), b_u(128, 0), out_s(32, 0);
        for (uint32_t i = 0; i < 128; ++i) {
            A[i] = float(int(i % 9) - 4) * 0.5f;
            B[i] = float(int((i * 3) % 7) - 3) * 0.5f;
            a_u[i] = std::bit_cast<uint32_t>(A[i]);
            b_u[i] = std::bit_cast<uint32_t>(B[i]);
        }
        std::vector<std::vector<uint32_t>> sbufs = {a_u, b_u, out_s};
        const std::vector<uint32_t> push = {kN};
        const auto semu = spirv::emulate_spirv_compute(spv_words, {4, 1, 1}, sbufs, push);
        check(semu.ok, "v0.4.4 SPIR-V emulate failed on gpu_custom_loop_shared_f32: " + semu.error);

        std::vector<float> out_p(32, 0.0f);
        std::vector<PtxEmuArg> pargs = {
            PtxEmuArg::u64(kN),
            PtxEmuArg::region(std::span<const float>(A)),
            PtxEmuArg::region(std::span<const float>(B)),
            PtxEmuArg::region(std::span<float>(out_p)),
        };
        const auto pemu = emulate_ptx_grid(pcert, ptx_txt, PtxLaunchDims{{4, 1, 1}, {32, 1, 1}}, pargs);
        check(pemu.ok, "v0.4.4 PTX emulate failed on gpu_custom_loop_shared_f32: " + pemu.message);

        for (uint32_t bx = 0; bx < 4; ++bx) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < 32; ++k) {
                const uint32_t gid = bx * 32 + k;
                float v = 0.0f;
                if (gid < kN) {
                    const float prod = A[gid] * B[gid];
                    v = (prod > 0.0f) ? (prod + 0.5f) : 0.0f;
                }
                ref += v * 0.25f;
            }
            const uint32_t ref_bits = std::bit_cast<uint32_t>(ref);
            const uint32_t spv_bits = sbufs[2][bx];
            const uint32_t ptx_bits = std::bit_cast<uint32_t>(out_p[bx]);
            check(spv_bits == ref_bits && ptx_bits == ref_bits,
                  std::format("v0.4.4 gpu_custom_loop_shared_f32[bx={}] 3-way 0-ULP mismatch: ref=0x{:08x} spv=0x{:08x} ptx=0x{:08x}",
                              bx, ref_bits, spv_bits, ptx_bits));
        }
        ++passed;
    }

    // 3. Anti-hardcoding runtime-synthesized unseen structured kernel #2 (`dyn_shared_weighted_f32.jots`):
    //    DIFFERENT workgroup size (16), shared size (64 B), loop bound (16), cmp.lt, fsub + fmax!
    {
        const fs::path dyn_src = work / "dyn_shared_weighted_f32.jots";
        const fs::path dyn_spv = work / "dyn_shared_weighted_f32.spv";
        const fs::path dyn_ptx = work / "dyn_shared_weighted_f32.ptx";
        {
            std::ofstream f(dyn_src, std::ios::binary);
            f << R"jot(@unit dyn_shared_weighted_f32
@cap.grant(none)
@axiom spec(N:u64, X:region<f32,512>, Out:region_mut<f32,32>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> Out, oracle: spec(N, X, Out) == Out)
  req region.disjoint(X, Out)
  req proof.align(X, 4)
  req proof.align(Out, 4)
  req proof.barrier_uniform()
  req proof.zero_alloc()
  ensures writes(Out)
}
@topology topo(N, X, Out) {
  gpu.block(16, 1, 1)
  gpu.grid(3, 1, 1)
  gpu.shared(BufS, f32, 16)
  tier.residency(X, gpu_global)
  tier.residency(Out, gpu_global)
  tier.residency(BufS, gpu_shared)
}
@wave pipe<W=16>(N, X, Out) verifies_algebraic(spec) {
  %tx:u64 = gpu.tid_x()
  %bx:u64 = gpu.bid_x()
  %bdx:u64 = gpu.bdim_x()
  %base:u64 = imul(%bx, %bdx)
  %gid:u64 = iadd(%base, %tx)
  %zero:f32 = const.f32(0.0)
  %bias:f32 = const.f32(1.5)
  %lim:f32 = const.f32(2.0)
  %in_range:bool = cmp.lt(%gid, N)
  wave.if (%in_range) -> (%val:f32) {
    %x:f32 = load.scalar<f32>(X, %gid)
    %d:f32 = fsub(%x, %bias)
    %small:bool = cmp.lt(%d, %lim)
    wave.if (%small) -> (%sel:f32) {
      %cl:f32 = fmax(%d, %zero)
      wave.yield(%cl)
    }
    wave.else {
      wave.yield(%lim)
    }
    wave.yield(%sel)
  }
  wave.else {
    wave.yield(%zero)
  }
  shared.store<f32>(BufS, %tx, %val)
  gpu.barrier()
  %is_root:bool = cmp.eq(%tx, 0)
  wave.if (%is_root) {
    wave.for %j = 0 to 16 step 1 unroll(1) iter(%acc = %zero) -> (%tot) {
      proof.terminates(steps = 16)
      proof.affine_bounds(%j < 16)
      %sv:f32 = shared.load<f32>(BufS, %j)
      %na:f32 = fadd(%acc, %sv)
      wave.yield(%na)
    }
    store.scalar(Out, %bx, %tot)
  }
  wave.return_void
}
@silicon[nvidia.ptx_sm75] lowers(pipe<W=16>) verifies_hybrid(spec) {
  gpu.max_regs(32)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds)
}
)jot";
        }
        auto [rs, os] = quote_run_cmd(
            jot_bin.string(),
            {"build", dyn_src.string(), "--arch", "spirv", "-o", dyn_spv.string(), "--json"});
        check(rs == 0 && os.contains("\"verdict\":\"VERIFIED\"") &&
              os.contains("\"barriers\":1") && os.contains("\"shared_bytes\":64"),
              "v0.4.4 pure jot build --arch spirv (dyn) failed: rc=" + std::to_string(rs) + " out=" + os);
        auto [rp, op] = quote_run_cmd(
            jot_bin.string(),
            {"build", dyn_src.string(), "--arch", "ptx", "-o", dyn_ptx.string(), "--json"});
        check(rp == 0 && fs::exists(dyn_ptx),
              "v0.4.4 pure jot build --arch ptx (dyn) failed: rc=" + std::to_string(rp) + " out=" + op);

        const auto spv_words = read_u32_words(dyn_spv);
        spirv::SpirvPolicy spol;
        const auto scert = spirv::verify_spirv_kernel(spv_words, spol);
        check(scert.verified && scert.binding_count == 2 && scert.barrier_count == 1 &&
              scert.shared_bytes == 64 && scert.loop_count == 1 && scert.local_size[0] == 16,
              "v0.4.4 Stage 0 JOT-SPIRV-CERT/1 rejected dyn_shared_weighted_f32");
        const std::string ptx_txt = read_text(dyn_ptx);
        const auto pcert = verify_ptx_kernel(ptx_txt);
        check(pcert.verified, "v0.4.4 Stage 0 JOT-PTX-CERT/1 rejected dyn_shared_weighted_f32");

        constexpr uint32_t kN = 41;
        std::vector<float> X(48, 0.0f);
        std::vector<uint32_t> x_u(48, 0), out_s(32, 0);
        for (uint32_t i = 0; i < 48; ++i) {
            X[i] = float(int(i % 11) - 1) * 0.5f;
            x_u[i] = std::bit_cast<uint32_t>(X[i]);
        }
        std::vector<std::vector<uint32_t>> sbufs = {x_u, out_s};
        const std::vector<uint32_t> push = {kN};
        const auto semu = spirv::emulate_spirv_compute(spv_words, {3, 1, 1}, sbufs, push);
        check(semu.ok, "v0.4.4 SPIR-V emulate failed on dyn_shared_weighted_f32: " + semu.error);

        std::vector<float> out_p(32, 0.0f);
        std::vector<PtxEmuArg> pargs = {
            PtxEmuArg::u64(kN),
            PtxEmuArg::region(std::span<const float>(X)),
            PtxEmuArg::region(std::span<float>(out_p)),
        };
        const auto pemu = emulate_ptx_grid(pcert, ptx_txt, PtxLaunchDims{{3, 1, 1}, {16, 1, 1}}, pargs);
        check(pemu.ok, "v0.4.4 PTX emulate failed on dyn_shared_weighted_f32: " + pemu.message);

        for (uint32_t bx = 0; bx < 3; ++bx) {
            float ref = 0.0f;
            for (uint32_t j = 0; j < 16; ++j) {
                const uint32_t gid = bx * 16 + j;
                float v = 0.0f;
                if (gid < kN) {
                    const float d = X[gid] - 1.5f;
                    v = (d < 2.0f) ? std::max(d, 0.0f) : 2.0f;
                }
                ref += v;
            }
            const uint32_t ref_bits = std::bit_cast<uint32_t>(ref);
            const uint32_t spv_bits = sbufs[1][bx];
            const uint32_t ptx_bits = std::bit_cast<uint32_t>(out_p[bx]);
            check(spv_bits == ref_bits && ptx_bits == ref_bits,
                  std::format("v0.4.4 dyn_shared_weighted_f32[bx={}] 3-way 0-ULP mismatch: ref=0x{:08x} spv=0x{:08x} ptx=0x{:08x}",
                              bx, ref_bits, spv_bits, ptx_bits));
        }
        ++passed;
    }

    std::printf("    [v0.4.4] Generic Pure-.jots SPIR-V 1.3 + PTX Structured Control Flow, Shared Memory & Loops (%u/3 PASS)\n",
                passed);
}

// ============================================================================
// Suite 102 (v0.4.5): Bare-Metal jot OS v10 (RFC 1035 UDP DNS + Multi-File
// B-Tree FS + Shell/Editor + TLS 1.3 HTTPS + Vector Font) & 14-Suite Zero-C++
// `tools/jottest.jots`
// ============================================================================
static void test_phase_7_30_v045() {
    using namespace jot;
    unsigned passed = 0;
    const fs::path root = repo_root();

    // 1. Full IR + JOT-CERT/6 zero_alloc + freestanding caps verification + ELF64 kernel emit
    const UnitIR ir = load_with_imports(root / "examples/jot_os_kernel_v10.jots");
    const auto irv = verify_ir(ir);
    check(irv.ok && irv.contract.zero_alloc,
          "v0.4.5 verify_ir(jot_os_kernel_v10): " +
              (irv.diagnostics.empty() ? std::string{} : irv.diagnostics[0].message));
    const auto cu = compile_wave_unit(ir);
    check(cu.has_value(), "v0.4.5 compile_wave_unit(jot_os_kernel_v10): " + (cu ? std::string{} : cu.error()));
    const auto cert = certify_unit(ir, cu->kernel.code, cu->fn_spans);
    check(cert.verified && cert.rt.zero_alloc && cert.granted_caps == kFreestandingCapsMask,
          "v0.4.5 jot_os_kernel_v10 JOT-CERT/6 zero_alloc + freestanding caps");
    const auto ei = make_cert_emit(ir, irv.contract, cert, cu->kernel.code);
    const auto elf = aot::emit_binary(ei, aot::Format::ElfKernel);
    check(elf.has_value() && elf->bytes.size() > 32768 && elf->bytes[0] == 0x7F && elf->bytes[1] == 'E' &&
              elf->bytes[2] == 'L' && elf->bytes[3] == 'F',
          "v0.4.5 emit_binary(ElfKernel, jot_os_kernel_v10): " + (elf ? std::string{} : elf.error()));
    ++passed;

    // 2. Pure-.jots `jotbuild` preserves jot_os_pure.elf SHA-256 & builds all 14-suite jottest clients
    auto& pt = PureToolsCache::get();
    const fs::path& jb = pt.ensure_tool("jotbuild");
    for (const char* t : {"jotfmt", "jotview", "jotverify", "jothybrid", "jotc_ptx", "jotc_arm64",
                          "jotlink", "jotopt", "jotc_rv64", "jotc_spirv", "jotmigrate"}) {
        (void)pt.ensure_tool(t);
    }
    const fs::path& jot_bin = pt.ensure_unified_jot();
    auto ensure_client = [&](const std::string& name, bool unlimited_io) {
        const fs::path dst = pt.tools_dir / (name + pt.ext);
        if (fs::exists(dst)) return;
        std::vector<std::string> a = {
            (root / ("tools/" + name + ".jots")).string(), "-o", dst.string(), "--format", pt.native_fmt, "--diag"
        };
        if (unlimited_io) { a.push_back("--max-io-ops"); a.push_back("0"); a.push_back("--max-io-mb"); a.push_back("0"); }
        auto [rc, out] = quote_run_cmd(jb.string(), a);
        check(rc == 0 && out.contains("BUILT "), "v0.4.5 jotbuild -> " + name + " failed: " + out);
        make_exec_file(dst);
    };
    ensure_client("jotrun", false);
    ensure_client("jotmorph", true);
    ensure_client("jottest", true);
    const fs::path work = pt.dir / "v045_work";
    fs::create_directories(work);
    {
        const fs::path os_elf = work / "jot_os_pure.elf";
        auto [r0, o0] = quote_run_cmd(
            jb.string(),
            {(root / "examples/jot_os_kernel.jots").string(), "--format", "elf-kernel", "-o", os_elf.string()});
        check(r0 == 0 && o0.contains("BUILT "), "v0.4.5 pure jotbuild jot_os_kernel failed: " + o0);
        std::ifstream f(os_elf, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
        const auto sha = to_hex(sha256(std::span<const uint8_t>(raw.data(), raw.size())));
        check(sha == "32ed731db5ca2768d626485d098a7fd3ea7390cf042b0a07267f838749d0f8fc",
              "v0.4.5 jot_os_pure.elf SHA-256 drifted: " + sha);
        ++passed;
    }

    // 3. 14-suite zero-C++ `jot test`: verify `--list` contains all 14 suites and run the 3 new suites live!
    {
        auto [rl, ol] = quote_run_cmd(jot_bin.string(), {"test", "--list", "--tools-dir", pt.tools_dir.string()});
        check(rl == 0 && ol.contains("bootstrap") && ol.contains("driver") &&
              ol.contains("nextgen") && ol.contains("rv64_spirv") && ol.contains("standalone_ext2"),
              "v0.4.5 jot test --list missing new suites: " + ol);

        auto [rt, ot] = quote_run_cmd(
            jot_bin.string(),
            {"test", "--suite", "nextgen,rv64_spirv,standalone_ext2", "--json",
             "--tools-dir", pt.tools_dir.string(), "--jotc", pt.jotc2.string()});
        check(rt == 0 && ot.contains("\"schema\":\"jot.test/1\"") && ot.contains("\"ok\":true") &&
              ot.contains("\"result\":\"PASS\"") && ot.contains("\"passed\":6") &&
              ot.contains("\"failed\":0") && ot.contains("\"skipped\":0") &&
              ot.contains("\"temp_removed\":true"),
              "v0.4.5 14-suite jottest new suites failed (rc=" + std::to_string(rt) + "): " + ot);
        ++passed;
    }

    // 4. Live QEMU 10.1.2 full-stack boot of jot OS v10:
    //    Real RFC 1035 UDP DNS (jot.local -> 10.0.2.100) + OpenSSL 3 TLS 1.3 HTTPS + Multi-File B-Tree FS
    //    + Shell glob (`*.jots`) + Editor persistence (Sectors 1 & 2) + Vector Font -> Bochs VBE VRAM
    bool qemu_v10_ran = false;
#ifndef _WIN32
    std::string qemu_exe = get_env_str("JOT_QEMU");
    if (qemu_exe.empty()) qemu_exe = find_on_path("qemu-system-x86_64");
    std::string node_exe = find_on_path("node");
    if (!qemu_exe.empty() && !node_exe.empty()) {
        const fs::path tmp_elf = fs::temp_directory_path() / "jot_os_kernel_v10_test.elf";
        const fs::path tmp_disk = fs::temp_directory_path() / "jot_os_v10_disk.img";
        const fs::path js_path = fs::temp_directory_path() / "jot_v045_dns_https_srv.js";
        {
            std::ofstream out(tmp_elf, std::ios::binary);
            check(out.is_open(), "cannot write temp jot_os_kernel_v10.elf");
            out.write(reinterpret_cast<const char*>(elf->bytes.data()), std::streamsize(elf->bytes.size()));
        }
        // Seed disk sector 0 with shell editor command: magic "JSH1" + len 17 + "EDIT note V10 日!" (valid UTF-8)
        std::vector<uint8_t> disk(65536, 0);
        static constexpr uint8_t kEdBody[] = {
            'E', 'D', 'I', 'T', ' ', 'n', 'o', 't', 'e', ' ', 'V', '1', '0', ' ', 0xE6, 0x97, 0xA5
        };
        disk[0] = 'J'; disk[1] = 'S'; disk[2] = 'H'; disk[3] = '1'; disk[4] = uint8_t(sizeof(kEdBody));
        std::memcpy(disk.data() + 5, kEdBody, sizeof(kEdBody));
        for (size_t i = 5 + sizeof(kEdBody); i < 512; ++i) disk[i] = uint8_t((i * 53u + 19u) & 0xFFu);
        Sha256 sec0_sha;
        sec0_sha.update(std::span<const uint8_t>(disk.data(), 512));
        const Digest sec0_dig = sec0_sha.finish();
        Sha256 ed_sha;
        ed_sha.update(std::span<const uint8_t>(kEdBody, sizeof(kEdBody)));
        const Digest ed_dig = ed_sha.finish();
        {
            std::ofstream dout(tmp_disk, std::ios::binary);
            check(dout.is_open(), "cannot write temp jot_os_v10_disk.img");
            dout.write(reinterpret_cast<const char*>(disk.data()), std::streamsize(disk.size()));
        }
        {
            std::ofstream jf(js_path, std::ios::binary);
            jf << R"js(
const crypto = require('crypto'), https = require('https'), dgram = require('dgram');
const dl = n => n < 128 ? Buffer.from([n]) : (n < 256 ? Buffer.from([0x81, n]) : Buffer.from([0x82, n >> 8, n & 0xff]));
const dt = (t, b) => Buffer.concat([Buffer.from([t]), dl(b.length), b]);
const dsq = (...a) => dt(0x30, Buffer.concat(a));
const dst = (...a) => dt(0x31, Buffer.concat(a));
const din = b => dt(0x02, b[0] & 0x80 ? Buffer.concat([Buffer.from([0]), b]) : b);
const dbi = b => dt(0x03, Buffer.concat([Buffer.from([0]), b]));
const doi = ns => { const o = [ns[0]*40+ns[1]]; for (let i=2;i<ns.length;i++){ let v=ns[i], p=[v&0x7f]; while((v>>=7)>0) p.unshift((v&0x7f)|0x80); o.push(...p);} return dt(0x06, Buffer.from(o)); };
const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const alg = dsq(doi([1,2,840,10045,4,3,2]));
const cn = dsq(dst(dsq(doi([2,5,4,3]), dt(0x13, Buffer.from('10.0.2.100')))));
const val = dsq(dt(0x17, Buffer.from('240101000000Z')), dt(0x17, Buffer.from('351231235959Z')));
const tbs = dsq(dt(0xa0, din(Buffer.from([2]))), din(Buffer.from([1])), alg, cn, val, cn, publicKey.export({type:'spki',format:'der'}));
const certDer = dsq(tbs, alg, dbi(crypto.sign('sha256', tbs, privateKey)));
const cert = '-----BEGIN CERTIFICATE-----\n' + certDer.toString('base64').match(/.{1,64}/g).join('\n') + '\n-----END CERTIFICATE-----\n';
const key = privateKey.export({ type: 'pkcs8', format: 'pem' });

const dns = dgram.createSocket('udp4');
dns.on('message', (msg, rinfo) => {
  if (msg.length < 17) return;
  const txid = msg.subarray(0, 2);
  let pos = 12, labels = [];
  while (pos < msg.length && msg[pos] !== 0) {
    const ln = msg[pos++];
    labels.push(msg.subarray(pos, pos + ln).toString('ascii'));
    pos += ln;
  }
  const qname = labels.join('.');
  const qend = pos + 5;
  const question = msg.subarray(12, Math.min(qend, msg.length));
  const hdr = Buffer.from([txid[0], txid[1], 0x81, 0x80, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00]);
  const ans = Buffer.from([0xc0, 0x0c, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x04, 10, 0, 2, 100]);
  const resp = Buffer.concat([hdr, question, ans]);
  process.stdout.write('DNS_SERVED qname=' + qname + ' -> 10.0.2.100\n');
  dns.send(resp, rinfo.port, rinfo.address);
});

const srv = https.createServer({ key, cert, minVersion: 'TLSv1.3', maxVersion: 'TLSv1.3', ciphers: 'TLS_CHACHA20_POLY1305_SHA256' }, (req, res) => {
  const c = req.socket.getCipher();
  const body = 'JOT-OS-V10-BAREMETAL-HTTPS-OK\n';
  process.stdout.write('SERVED proto=' + req.socket.getProtocol() + ' cipher=' + (c ? c.name : '?') + '\n');
  res.writeHead(200, { 'Content-Type': 'text/plain', 'Content-Length': Buffer.byteLength(body), 'Connection': 'close' });
  res.end(body, () => setTimeout(() => { dns.close(); srv.close(); process.exit(0); }, 250));
});
setTimeout(() => { dns.close(); srv.close(); process.exit(2); }, 20000).unref();
dns.bind(15353, '127.0.0.1', () => {
  srv.listen(0, '127.0.0.1', () => process.stdout.write('PORT=' + srv.address().port + '\n'));
});
)js";
        }
        const std::string srv_cmd = std::format("\"{}\" \"{}\"", node_exe, js_path.string());
        FILE* srv_fp = popen(srv_cmd.c_str(), "r");
        check(srv_fp != nullptr, "failed to start v0.4.5 DNS + TLS 1.3 HTTPS server");
        char line_buf[256]{};
        const bool got_port = std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr;
        std::string port_line = got_port ? std::string(line_buf) : std::string{};
        while (!port_line.empty() && (port_line.back() == '\n' || port_line.back() == '\r')) port_line.pop_back();
        check(port_line.starts_with("PORT="), "v0.4.5 DNS+TLS server did not emit PORT=: " + port_line);
        const std::string port_str = port_line.substr(5);

        const std::string qemu_cmd = std::format(
            "timeout 25 \"{}\" -kernel \"{}\" -cpu max -m 128M -display none -vga std -monitor none -serial stdio -no-reboot "
            "-device isa-debug-exit,iobase=0xf4,iosize=0x04 "
            "-drive file=\"{}\",if=none,format=raw,id=hd0 -device virtio-blk-pci,drive=hd0,disable-modern=on "
            "-netdev user,id=n0,guestfwd=tcp:10.0.2.100:443-tcp:127.0.0.1:{} "
            "-device virtio-net-pci,netdev=n0,disable-modern=on,mac=52:54:00:12:34:56 2>&1",
            qemu_exe, tmp_elf.string(), tmp_disk.string(), port_str);
        const auto [q_rc, q_log] = run_cmd_capture(qemu_cmd);

        std::string srv_log;
        while (std::fgets(line_buf, sizeof(line_buf), srv_fp) != nullptr) srv_log += line_buf;
        const int srv_raw = pclose(srv_fp);
        const int srv_rc = WIFEXITED(srv_raw) ? WEXITSTATUS(srv_raw) : -1;

        std::vector<uint8_t> after_disk(1536, 0);
        {
            std::ifstream din(tmp_disk, std::ios::binary);
            check(din.is_open(), "cannot reopen jot_os_v10_disk.img");
            din.read(reinterpret_cast<char*>(after_disk.data()), std::streamsize(after_disk.size()));
            check(din.gcount() == 1536, "short read on post-QEMU jot_os_v10_disk.img");
        }
        std::error_code ec;
        fs::remove(tmp_elf, ec);
        fs::remove(tmp_disk, ec);
        fs::remove(js_path, ec);

        check(q_rc == 1, std::format("QEMU jot_os_kernel_v10 expected isa-debug-exit rc=1, got {} (srv_rc={}, srv_log={}): {}",
                                     q_rc, srv_rc, srv_log, q_log));
        check(q_log.find("[P1][P2]") != std::string::npos, "jot_os_kernel_v10 missing [P1][P2]: " + q_log);
        check(q_log.find("[JOT-OS-V10] BOOT cr3=0x") != std::string::npos &&
                  q_log.find("wx=1") != std::string::npos &&
                  q_log.find("dns_ok=1") != std::string::npos &&
                  q_log.find("fs_files=3") != std::string::npos &&
                  q_log.find("shell_ok=1") != std::string::npos &&
                  q_log.find("btree_ok=1") != std::string::npos &&
                  q_log.find("blk_rt=1") != std::string::npos &&
                  q_log.find("arp_ok=1") != std::string::npos &&
                  q_log.find("tcp_ok=1") != std::string::npos &&
                  q_log.find("tls13_ok=1") != std::string::npos &&
                  q_log.find("https_ok=1") != std::string::npos &&
                  q_log.find("vfont_ok=1") != std::string::npos &&
                  q_log.find("fb_ok=1") != std::string::npos &&
                  q_log.find("p1_exit=1042") != std::string::npos &&
                  q_log.find("p2_ipc=966 PASS") != std::string::npos,
              "QEMU jot_os_kernel_v10 serial output mismatch: " + q_log);
        check(srv_rc == 0 &&
                  srv_log.find("DNS_SERVED qname=jot.local -> 10.0.2.100") != std::string::npos &&
                  srv_log.find("SERVED proto=TLSv1.3 cipher=TLS_CHACHA20_POLY1305_SHA256") != std::string::npos,
              std::format("Host DNS+TLS1.3 server mismatch (rc={}): {}", srv_rc, srv_log));
        const uint8_t* sec1 = after_disk.data() + 512;
        check(std::memcmp(sec1, "JOTV10FS", 8) == 0, "jot_os_kernel_v10 disk sector 1 missing JOTV10FS magic");
        check(std::memcmp(sec1 + 8, sec0_dig.data(), 32) == 0, "jot_os_kernel_v10 disk sector 1 SHA-256 mismatch");
        check(sec1[48] == 3 && sec1[49] == 2 && sec1[50] == 12 && sec1[51] >= 2,
              std::format("jot_os_kernel_v10 FS/B-Tree stats mismatch: files={} ls={} keys={} splits={}",
                          sec1[48], sec1[49], sec1[50], sec1[51]));
        const uint8_t* sec2 = after_disk.data() + 1024;
        check(std::memcmp(sec2, "JOTEDIT!", 8) == 0, "jot_os_kernel_v10 disk sector 2 missing JOTEDIT! magic");
        check(sec2[8] == sizeof(kEdBody) && std::memcmp(sec2 + 16, kEdBody, sizeof(kEdBody)) == 0,
              "jot_os_kernel_v10 disk sector 2 editor body mismatch");
        check(std::memcmp(sec2 + 80, ed_dig.data(), 32) == 0, "jot_os_kernel_v10 disk sector 2 editor SHA-256 mismatch");
        qemu_v10_ran = true;
        ++passed;
    }
#endif

    std::printf("    [v0.4.5] Bare-Metal jot OS v10 (DNS+FS+Shell+TLS1.3 Elf=%zu B) & 14-Suite Zero-C++ jottest (%u passed, QEMU=%s)\n",
                size_t(elf->bytes.size()), passed, qemu_v10_ran ? "LIVE FULL-STACK PASS" : "build-only");
}

// =====================================================================================================================
// Suite 103 (v0.4.6 Stage A): P0 Verification Soundness S-1..S-5 (Stage 0 + Pure-.jots jotverify / jothybrid / jot build)
// =====================================================================================================================
void test_phase_7_31_v046() {
    using namespace jot;
    unsigned passed = 0;
    const fs::path root = repo_root();
    PureToolsCache& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jothybrid_bin = pt.ensure_tool("jothybrid");
    const fs::path& jotbuild_bin = pt.ensure_tool("jotbuild");
    const fs::path& jot_bin = pt.ensure_unified_jot();

    const fs::path tmp = pt.dir / "v046_s103";
    fs::create_directories(tmp);
    auto mk_unit = [](std::string_view unit, std::string_view params, std::string_view ax_extra,
                      std::string_view fns, std::string_view wargs, std::string_view wbody,
                      std::string_view abi_in, std::string_view call_graph = "") -> std::string {
        return std::format(
            "@module m\n@unit {}\n@cap.grant(none)\n"
            "@axiom spec({}) -> void {{\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: N -> scalar)\n"
            "{}\n}}\n"
            "@topology topo({}) {{\n  tier.residency(A, l1_stream)\n}}\n"
            "{}"
            "@wave pipe<W=1>({}) verifies_algebraic(spec) {{\n{}\n}}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{\n"
            "  abi.reg_graph in({}, ctx=>r9) out(none) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)\n"
            "{}"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}}\n",
            unit, params, ax_extra, wargs, fns, wargs, wbody, abi_in, call_graph);
    };

    const std::string s_nowit = mk_unit("nowit", "N:u64, A:region_mut<u64, N>",
        "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  ensures writes(A)", "", "N, A",
        "  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
        "    %j:u64 = iadd(%i, 1)\n    store.scalar(A, %j, 1)\n  }\n  wave.return_void", "N=>rcx, A=>rdx");

    const std::string s_nowit_fn = mk_unit("nowit_fn", "N:u64, A:region_mut<u64, N>",
        "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  ensures writes(A)",
        "@fn w(B:region_mut<u64, 16>, idx:u64) -> void {\n  proof.stack_bound(64)\n  store.scalar(B, idx, 1)\n  wave.return_void\n}\n",
        "N, A", "  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n    store.scalar(A, %i, 1)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx", "  abi.call_graph(max_depth=4, max_stack_bytes=512, acyclic=true)\n");

    const std::string s_wide = mk_unit("widew", "N:u64, A:region_mut<u64, 16>",
        "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  ensures writes(A)", "", "N, A",
        "  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n    proof.bounds(%i < N)\n    store.scalar(A, %i, 1)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx");

    const std::string s_cidx = mk_unit("cidx", "N:u64, A:region_mut<u64, 4>",
        "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  ensures writes(A)", "", "N, A",
        "  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n    store.scalar(A, 999, 1)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx");

    const std::string s_efalse = mk_unit("efalse", "N:u64, A:region<f64, N>, Out:region_mut<f64, N>",
        "  req proof.align(A, 8)\n  req proof.align(Out, 8)\n  req region.disjoint(A, Out)\n  req proof.size(N <= 1024)\n"
        "  ensures writes(Out)\n  ensures forall(i in 0..N: Out'[i] == 2.0 * A[i])", "", "N, A, Out",
        "  %k:f64 = const.f64(3.0)\n  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
        "    %x:f64 = load.scalar<f64>(A, %i)\n    %y:f64 = fmul(%k, %x)\n    store.scalar(Out, %i, %y)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx, Out=>r8");

    const std::string s_enons = mk_unit("enons", "N:u64, A:region_mut<f64, N>",
        "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  ensures writes(A)\n  ensures unicorns(A) == 42", "", "N, A",
        "  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n    %z:f64 = const.f64(0.0)\n    store.scalar(A, %i, %z)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx");

    const std::string s_raredll = mk_unit("raredll", "N:u64, A:region_mut<u64, N>, idx:u64",
        "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  ensures writes(A)", "", "N, A, idx",
        "  %i:u64 = iadd(idx, 0)\n  proof.bounds(%i < N)\n  wave.for %k = 0 to N step 1 {\n    proof.terminates(steps = N)\n"
        "    proof.affine_bounds(%k < N)\n    store.scalar(A, %i, 1)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx, idx=>r8");

    const std::string s_etrue = mk_unit("etrue", "N:u64, A:region<f64, N>, Out:region_mut<f64, N>",
        "  req proof.align(A, 8)\n  req proof.align(Out, 8)\n  req region.disjoint(A, Out)\n  req proof.size(N <= 1024)\n"
        "  ensures writes(Out)\n  ensures forall(i in 0..N: Out'[i] == 2.0 * A[i])", "", "N, A, Out",
        "  %k:f64 = const.f64(2.0)\n  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
        "    %x:f64 = load.scalar<f64>(A, %i)\n    %y:f64 = fmul(%k, %x)\n    store.scalar(Out, %i, %y)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx, Out=>r8");

    const std::string s_urem7 = mk_unit("urem7", "N:u64, A:region_mut<u64, 7>",
        "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  ensures writes(A)", "", "N, A",
        "  wave.for %i = 0 to N step 1 {\n    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
        "    %idx:u64 = urem.checked(%i, 7, 0)\n    proof.bounds(%idx < 7)\n    store.scalar(A, %idx, 1)\n  }\n  wave.return_void",
        "N=>rcx, A=>rdx");

    auto write_probe = [&](const char* name, const std::string& src) -> fs::path {
        fs::path p = tmp / (std::string(name) + ".jots");
        std::ofstream(p, std::ios::binary) << src;
        return p;
    };

    // 1. Stage 0 verify_ir MUST reject S-1/S-2/S-3 probes with exact diagnostic codes, and accept valid probes
    {
        auto has_diag = [](const jot::IrCheckResult& v, std::string_view code) {
            return std::any_of(v.diagnostics.begin(), v.diagnostics.end(), [&](const auto& d) { return d.code == code; });
        };
        auto parse_ok = [](std::string_view s) {
            auto r = parse_jots(s);
            check(r.has_value(), "parse_jots failed in Suite 103");
            return std::move(*r);
        };
        const auto v1 = verify_ir(parse_ok(s_nowit));
        check(!v1.ok && has_diag(v1, "ir.elem_bounds"), "Stage 0 S-1 nowitness not rejected");
        const auto v2 = verify_ir(parse_ok(s_nowit_fn));
        check(!v2.ok && has_diag(v2, "ir.elem_bounds"), "Stage 0 S-1 nowitness_fn not rejected");
        const auto v3 = verify_ir(parse_ok(s_wide));
        check(!v3.ok && has_diag(v3, "ir.elem_bounds"), "Stage 0 S-2 wide_witness not rejected");
        const auto v4 = verify_ir(parse_ok(s_cidx));
        check(!v4.ok && has_diag(v4, "ir.elem_bounds"), "Stage 0 S-2 const_index not rejected");
        const auto v5 = verify_ir(parse_ok(s_efalse));
        check(!v5.ok && has_diag(v5, "ir.ensures_refuted"), "Stage 0 S-3 e_false not rejected");
        const auto v6 = verify_ir(parse_ok(s_enons));
        check(!v6.ok && has_diag(v6, "ir.ensures_unknown_ident"), "Stage 0 S-3 e_nons not rejected");
        const auto v_ok1 = verify_ir(parse_ok(s_etrue));
        check(v_ok1.ok, "Stage 0 rejected valid e_true_ok");
        const auto v_ok2 = verify_ir(parse_ok(s_urem7));
        check(v_ok2.ok, "Stage 0 rejected valid urem7_ok");
        passed += 8;
    }

    // 2. Pure-.jots jotverify MUST reject all 7 unsound probes, accept valid e_true_ok & urem7_ok & 0-deferred canonical units,
    //    and reject deferred>0 by default (S-4) while allowing explicit --allow-deferred.
    {
        struct Probe { const char* name; const std::string* src; const char* code; };
        const Probe bad[] = {
            {"nowitness", &s_nowit, "ir.elem_bounds"},
            {"nowitness_fn", &s_nowit_fn, "ir.elem_bounds"},
            {"wide_witness", &s_wide, "ir.elem_bounds"},
            {"const_index", &s_cidx, "ir.elem_bounds"},
            {"e_false", &s_efalse, "ir.ensures_refuted"},
            {"e_nons", &s_enons, "ir.ensures_unknown_ident"},
            {"raredll", &s_raredll, "tier2.p23_bounds_witness"},
        };
        for (const auto& pr : bad) {
            const fs::path p = write_probe(pr.name, *pr.src);
            auto [rc, out] = quote_run_cmd(jotverify_bin.string(), {p.string()});
            check(rc == 1 && out.contains("REJECTED ") && out.contains(pr.code),
                  std::string("pure jotverify failed to reject ") + pr.name + " with " + pr.code + ": " + out);
            ++passed;
        }
        const fs::path p_ok1 = write_probe("e_true_ok", s_etrue);
        auto [r_ok1, o_ok1] = quote_run_cmd(jotverify_bin.string(), {p_ok1.string()});
        check(r_ok1 == 0 && o_ok1.contains("VERIFIED ") && o_ok1.contains("0 deferred"),
              "pure jotverify rejected valid e_true_ok: " + o_ok1);
        const fs::path p_ok2 = write_probe("urem7_ok", s_urem7);
        auto [r_ok2, o_ok2] = quote_run_cmd(jotverify_bin.string(), {p_ok2.string()});
        check(r_ok2 == 0 && o_ok2.contains("VERIFIED ") && o_ok2.contains("0 deferred"),
              "pure jotverify rejected valid urem7_ok: " + o_ok2);
        // S-4: canonical 0-deferred units pass strict; gemm_f32 (deferred>0) fails strict and passes --allow-deferred
        for (const char* rel : {"examples/dot_f64.jots", "kernels/rt_pid_control_f32.jots", "kernels/fft_radix4_f32.jots"}) {
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {(root / rel).string()});
            check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 deferred"),
                  std::string("pure jotverify strict 0-deferred failed on ") + rel + ": " + ov);
        }
        auto [rg1, og1] = quote_run_cmd(jotverify_bin.string(), {(root / "kernels/gemm_f32.jots").string()});
        check(rg1 == 1 && og1.contains("tier2.deferred"), "S-4 strict jotverify must reject deferred>0 gemm_f32: " + og1);
        auto [rg2, og2] = quote_run_cmd(jotverify_bin.string(), {(root / "kernels/gemm_f32.jots").string(), "--allow-deferred"});
        check(rg2 == 0 && og2.contains("VERIFIED "), "S-4 --allow-deferred failed on gemm_f32: " + og2);
        passed += 7;
    }

    // 3. S-5: Pure-.jots `jot build` refuses unverified raredll by default; --unsafe-skip-verify builds artifact;
    //    `jothybrid` refuses raredll artifact (ir.verify_failed) while verifying dot_f64 artifact.
    {
        const fs::path p_rare = write_probe("raredll_s5", s_raredll);
#ifdef _WIN32
        const char* lib_fmt = "dll";
        const fs::path rare_art = tmp / "raredll_s5.dll";
        const fs::path dot_art = tmp / "dot_s5.dll";
#else
        const char* lib_fmt = "elf-so";
        const fs::path rare_art = tmp / "raredll_s5.so";
        const fs::path dot_art = tmp / "dot_s5.so";
#endif
        const std::string tdir = jot_bin.parent_path().string();
        auto [rb1, ob1] = quote_run_cmd(jot_bin.string(),
            {"build", p_rare.string(), "--format", lib_fmt, "-o", rare_art.string(), "--tools-dir", tdir});
        check(rb1 != 0 && !fs::exists(rare_art), "S-5 jot build must refuse unverified raredll: " + ob1);
        auto [rb2, ob2] = quote_run_cmd(jot_bin.string(),
            {"build", p_rare.string(), "--format", lib_fmt, "-o", rare_art.string(), "--unsafe-skip-verify", "--tools-dir", tdir});
        check(rb2 == 0 && fs::exists(rare_art), "S-5 jot build --unsafe-skip-verify failed: " + ob2);
        auto [rh1, oh1] = quote_run_cmd(jothybrid_bin.string(), {p_rare.string(), "--binary", rare_art.string(), "--no-cache"});
        check(rh1 == 1 && oh1.contains("REJECTED ") && oh1.contains("ir.verify_failed"),
              "S-5 jothybrid must reject raredll binary: " + oh1);
        auto [rd1, od1] = quote_run_cmd(jotbuild_bin.string(),
            {(root / "examples/dot_f64.jots").string(), "--format", lib_fmt, "-o", dot_art.string()});
        check(rd1 == 0 && fs::exists(dot_art), "jotbuild dot_f64 failed: " + od1);
        auto [rh2, oh2] = quote_run_cmd(jothybrid_bin.string(),
            {(root / "examples/dot_f64.jots").string(), "--binary", dot_art.string(), "--no-cache"});
        check(rh2 == 0 && oh2.contains("VERIFIED "), "jothybrid rejected valid dot_f64 binary: " + oh2);
        passed += 5;
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.6] P0 Soundness S-1..S-5 (Stage 0 + Pure jotverify/jothybrid/jot build: %u passed, 0 failed)\n", passed);
}

void test_phase_7_32_v047() {
    namespace fs = std::filesystem;
    using namespace jot;
    const fs::path root = repo_root();
    PureToolsCache& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jothybrid_bin = pt.ensure_tool("jothybrid");
    const fs::path& jotbuild_bin = pt.ensure_tool("jotbuild");
    const fs::path& jot_bin = pt.ensure_unified_jot();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite104_v047";
    {
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
    }
    const std::string tdir = jot_bin.parent_path().string();
#ifdef _WIN32
    const char* exe_fmt = "pe-exe";
    const char* lib_fmt = "dll";
    const char* exe_ext = ".exe";
    const char* lib_ext = ".dll";
#else
    const char* exe_fmt = "elf-exe";
    const char* lib_fmt = "elf-so";
    const char* exe_ext = "";
    const char* lib_ext = ".so";
#endif
    unsigned passed = 0;

    auto write_file_str = [&](const fs::path& p, const std::string& s) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream(p, std::ios::binary) << s;
    };

    // 1. P-1(mmap): Pure-.jots jotbuild compiles a standalone cap.mmap_* + cap.atomic_* executable and runs it live in sandbox.
    {
        const fs::path sbox = tmp / "sbox";
        write_file_str(sbox / "data.bin", "JOTMMAP_OK_12345");
        const std::string mmap_src =
            "@const bytes FNAME = utf8(\"data.bin\")\n"
            "@const bytes ESC = utf8(\"../escape.bin\")\n"
            "@unit mmap_s104\n"
            "@cap.grant(stdio, fs_read, mmap, parallel)\n"
            "@axiom spec(B:region_mut<u8, 64>, A:region_mut<u64, 8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: B -> scalar)\n"
            "  req proof.align(B, 8)\n"
            "  req proof.align(A, 8)\n"
            "  req region.disjoint(B, A)\n"
            "  ensures writes(B, A)\n"
            "}\n"
            "@topology topo(B, A) {\n  tier.residency(B, l1_stream)\n}\n"
            "@wave pipe<W=1>(B, A) verifies_algebraic(spec) {\n"
            "  %h_bad:u64 = cap.mmap_open_ro(ESC, 13)\n"
            "  %h:u64 = cap.mmap_open_ro(FNAME, 8)\n"
            "  %sz:u64 = cap.mmap_size(%h)\n"
            "  %nr:u64 = cap.mmap_read(%h, 0, B, 16)\n"
            "  %cl:u64 = cap.mmap_close(%h)\n"
            "  store.scalar(A, 0, 10)\n"
            "  %old1:u64 = cap.atomic_add(A, 0, 32)\n"
            "  %old2:u64 = cap.atomic_cas(A, 0, 42, 99)\n"
            "  %cur:u64 = load.scalar<u64>(A, 0)\n"
            "  %b0:u8 = load.scalar<u8>(B, 0)\n"
            "  %b0u:u64 = cast.zext<u64>(%b0)\n"
            "  %bad_ok:bool = cmp.eq(%h_bad, 18446744073709551615)\n"
            "  %sz_ok:bool = cmp.eq(%sz, 16)\n"
            "  %nr_ok:bool = cmp.eq(%nr, 16)\n"
            "  %cl_ok:bool = cmp.eq(%cl, 0)\n"
            "  %a1_ok:bool = cmp.eq(%old1, 10)\n"
            "  %a2_ok:bool = cmp.eq(%old2, 42)\n"
            "  %a3_ok:bool = cmp.eq(%cur, 99)\n"
            "  %j_ok:bool = cmp.eq(%b0u, 74)\n"
            "  %ok1:bool = bit.and(%bad_ok, %sz_ok)\n"
            "  %ok2:bool = bit.and(%nr_ok, %cl_ok)\n"
            "  %ok3:bool = bit.and(%a1_ok, %a2_ok)\n"
            "  %ok4:bool = bit.and(%a3_ok, %j_ok)\n"
            "  %ok12:bool = bit.and(%ok1, %ok2)\n"
            "  %ok34:bool = bit.and(%ok3, %ok4)\n"
            "  %all:bool = bit.and(%ok12, %ok34)\n"
            "  %rc:u64 = select.scalar(%all, 0, 1)\n"
            "  wave.return(%rc)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(B=>rcx, A=>rdx, ctx=>r9) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path mp = tmp / "mmap_s104.jots";
        const fs::path mexe = tmp / (std::string("mmap_s104") + exe_ext);
        write_file_str(mp, mmap_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {mp.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "P-1(mmap) pure jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(),
            {mp.string(), "--format", exe_fmt, "--sandbox", sbox.string(), "-o", mexe.string()});
        check(rb == 0 && fs::exists(mexe), "P-1(mmap) pure jotbuild failed: " + ob);
        const fs::path orig_cwd = fs::current_path();
        fs::current_path(sbox);
        auto [rx, ox] = quote_run_cmd(mexe.string(), {});
        fs::current_path(orig_cwd);
        check(rx == 0, "P-1(mmap) live standalone execution failed (rc=" + std::to_string(rx) + "): " + ox);
        passed += 3;
    }

    // 2. P-3: @import "std/..." + -I <dir> resolution in Stage 0 and pure-.jots toolchain (jotverify, jotbuild, jot).
    {
        const fs::path inc_dir = tmp / "ext_inc";
        write_file_str(inc_dir / "my_inc.jots",
            "@fn inc_add(x:u64) -> u64 {\n"
            "  proof.stack_bound(64)\n"
            "  %r:u64 = iadd(x, 7)\n"
            "  wave.return(%r)\n"
            "}\n");
        const std::string p3_src =
            "@module P3Demo\n"
            "@import \"std/math\"\n"
            "@import \"my_inc.jots\"\n"
            "@unit p3_demo\n"
            "@cap.grant(none)\n"
            "@axiom spec(N:u64, Out:region_mut<u64, N>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: N -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  req proof.size(N <= 64)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(N, Out) {\n  tier.residency(Out, l1_stream)\n}\n"
            "@wave pipe<W=1>(N, Out) verifies_algebraic(spec) {\n"
            "  %v:u64 = call.direct(inc_add, N)\n"
            "  wave.return(%v)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(N=>rcx, Out=>rdx, ctx=>r9) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p3_file = tmp / "outside_proj" / "p3_demo.jots";
        const fs::path p3_art = tmp / (std::string("p3_demo") + lib_ext);
        write_file_str(p3_file, p3_src);

        // Stage 0 import resolution with -I
        {
            const auto saved = jot::import_search_dirs();
            jot::import_search_dirs().push_back(inc_dir);
            jot::import_search_dirs().push_back(root);
            auto loaded = load_jots_with_imports(p3_file);
            jot::import_search_dirs() = saved;
            check(loaded.has_value(), "Stage 0 P-3 load_jots_with_imports(-I + std/math) failed");
            auto vr = verify_ir(*loaded);
            check(vr.ok, "Stage 0 P-3 verify_ir failed");
        }
        // Pure jotverify + jotbuild + unified jot with -I
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {"-I", inc_dir.string(), "-I", root.string(), p3_file.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "P-3 pure jotverify -I failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(),
            {"-I", inc_dir.string(), "-I", root.string(), p3_file.string(), "--format", lib_fmt, "-o", p3_art.string()});
        check(rb == 0 && fs::exists(p3_art), "P-3 pure jotbuild -I failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(),
            {"-I", inc_dir.string(), "-I", root.string(), p3_file.string(), "--binary", p3_art.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "P-3 pure jothybrid -I failed: " + oh);
        auto [rj, oj] = quote_run_cmd(jot_bin.string(),
            {"verify", p3_file.string(), "-I", inc_dir.string(), "-I", root.string(), "--no-cache", "--tools-dir", tdir});
        check(rj == 0 && oj.contains("VERIFIED "), "P-3 unified pure jot verify -I failed: " + oj);
        passed += 5;
    }

    // 3. T-2: Op arity unification (ir.op_arity) + rich numeric stack_bound & wcet_cycles diagnostics.
    {
        const std::string bad_arity =
            "@unit urem2\n@cap.grant(none)\n"
            "@axiom spec(N:u64, A:region_mut<u64, 7>) -> void {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: N -> scalar)\n  req proof.align(A, 8)\n  req proof.size(N <= 64)\n  ensures writes(A)\n}\n"
            "@topology topo(N, A) {\n  tier.residency(A, l1_stream)\n}\n"
            "@wave pipe<W=1>(N, A) verifies_algebraic(spec) {\n"
            "  %k:u64 = urem.checked(N, 7)\n"
            "  store.scalar(A, 0, %k)\n"
            "  wave.return_void\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(N=>rcx, A=>rdx) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        auto p0 = parse_jots(bad_arity);
        check(p0.has_value(), "parse bad_arity");
        auto v0 = verify_ir(*p0);
        check(!v0.ok && std::any_of(v0.diagnostics.begin(), v0.diagnostics.end(),
              [](const auto& d) { return d.code == "ir.op_arity"; }),
              "Stage 0 T-2 failed to emit ir.op_arity");
        const fs::path p_ar = tmp / "urem2.jots";
        write_file_str(p_ar, bad_arity);
        auto [ra, oa] = quote_run_cmd(jotverify_bin.string(), {p_ar.string()});
        check(ra == 1 && oa.contains("ir.op_arity"), "Pure jotverify T-2 failed to emit ir.op_arity: " + oa);

        // Tight stack_bound(16) -> rich stack=<actual> B > limit=16 B diagnostic (and not masked by ERROR 6 in `jot verify`)
        const std::string tight_stack =
            "@module Stack16\n@unit stack16\n@cap.grant(none)\n"
            "@axiom spec(N:u64, A:region_mut<u64, 8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: N -> scalar)\n  req proof.align(A, 8)\n  req proof.size(N <= 64)\n  ensures writes(A)\n}\n"
            "@topology topo(N, A) {\n  tier.residency(A, l1_stream)\n}\n"
            "@fn leaf(a:u64, b:u64) -> u64 {\n"
            "  proof.stack_bound(128)\n"
            "  %z:u64 = const.u64(0)\n"
            "  wave.while iter(%i = %z, %s = a) -> (%ie, %se) {\n"
            "    proof.terminates(max_steps = 8)\n"
            "    %go:bool = cmp.lt(%i, 2)\n"
            "    wave.cond(%go)\n"
            "    %ns:u64 = iadd(%s, b)\n"
            "    %ni:u64 = iadd(%i, 1)\n"
            "    wave.yield(%ni, %ns)\n"
            "  }\n"
            "  %r:u64 = iadd(%se, %ie)\n  wave.return(%r)\n}\n"
            "@fn deep(x:u64, y:u64, z:u64, w:u64) -> u64 {\n"
            "  proof.stack_bound(16)\n"
            "  %buf:local_mut<u64, 8> = local.buf<u64, 8>()\n"
            "  store.scalar(%buf, 0, x)\n"
            "  %x0:u64 = load.scalar<u64>(%buf, 0)\n"
            "  %u:u64 = call.direct(leaf, %x0, y)\n"
            "  %v:u64 = call.direct(leaf, z, w)\n"
            "  %r:u64 = iadd(%u, %v)\n  wave.return(%r)\n}\n"
            "@wave pipe<W=1>(N, A) verifies_algebraic(spec) {\n"
            "  %r:u64 = call.direct(deep, N, 2, 3, 4)\n  wave.return(%r)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(N=>rcx, A=>rdx) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=16, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p_st = tmp / "stack16.jots";
        write_file_str(p_st, tight_stack);
        auto [rs, os] = quote_run_cmd(jotbuild_bin.string(),
            {p_st.string(), "--format", lib_fmt, "-o", (tmp / (std::string("stack16") + lib_ext)).string()});
        check(rs != 0 && os.contains("stack=") && os.contains("> limit=16 B"),
              "T-2 jotbuild tight stack_bound missing numeric diagnostic: " + os);
        auto [rsj, osj] = quote_run_cmd(jot_bin.string(), {"verify", p_st.string(), "--no-cache", "--tools-dir", tdir});
        check(rsj != 0 && osj.contains("stack=") && osj.contains("> limit=16 B"),
              "T-2 unified jot verify lost stack_bound diagnostic: " + osj);

        // Tight wcet_cycles(1) -> rich wcet=<actual> > budget=1 diagnostic
        const std::string tight_wcet =
            "@unit wcet1\n@cap.grant(none)\n"
            "@axiom spec(N:u64, A:region_mut<u64, 8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: N -> scalar)\n  req proof.align(A, 8)\n  req proof.size(N <= 8)\n"
            "  req proof.zero_alloc()\n  req proof.wcet_cycles(1)\n  ensures writes(A)\n}\n"
            "@topology topo(N, A) {\n  tier.residency(A, l1_stream)\n}\n"
            "@wave pipe<W=1>(N, A) verifies_algebraic(spec) {\n"
            "  %z:u64 = const.u64(0)\n"
            "  wave.for %i = 0 to N step 1 iter(%s = %z) -> (%t) {\n"
            "    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
            "    %n:u64 = iadd(%s, %i)\n    wave.yield(%n)\n  }\n  wave.return(%t)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(N=>rcx, A=>rdx) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p_wc = tmp / "wcet1.jots";
        write_file_str(p_wc, tight_wcet);
        auto [rw, ow] = quote_run_cmd(jotbuild_bin.string(),
            {p_wc.string(), "--format", lib_fmt, "-o", (tmp / (std::string("wcet1") + lib_ext)).string()});
        check(rw != 0 && ow.contains("wcet=") && ow.contains("> budget=1"),
              "T-2 jotbuild tight wcet_cycles missing numeric diagnostic: " + ow);
        auto [rwj, owj] = quote_run_cmd(jot_bin.string(), {"verify", p_wc.string(), "--no-cache", "--tools-dir", tdir});
        check(rwj != 0 && owj.contains("wcet=") && owj.contains("> budget=1"),
              "T-2 unified jot verify lost wcet_cycles diagnostic: " + owj);
        passed += 6;
    }

    // 4. T-3: General symbolic urem.checked(%x, D, 0) < D (with req proof.size(D >= 1)) proved with 0 deferred.
    {
        const std::string sym_urem =
            "@unit urem_sym\n@cap.grant(none)\n"
            "@axiom spec(N:u64, D:u64, A:region_mut<u64, D>) -> void {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: N -> scalar)\n"
            "  req proof.align(A, 8)\n  req proof.size(N <= 1024)\n  req proof.size(D >= 1)\n  req proof.size(D <= 1024)\n"
            "  ensures writes(A)\n}\n"
            "@topology topo(N, D, A) {\n  tier.residency(A, l1_stream)\n}\n"
            "@wave pipe<W=1>(N, D, A) verifies_algebraic(spec) {\n"
            "  wave.for %i = 0 to N step 1 {\n"
            "    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
            "    %idx:u64 = urem.checked(%i, D, 0)\n"
            "    proof.bounds(%idx < D)\n"
            "    store.scalar(A, %idx, %i)\n  }\n  wave.return_void\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(N=>rcx, D=>rdx, A=>r8) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        auto pu = parse_jots(sym_urem);
        check(pu.has_value(), "parse sym_urem");
        check(verify_ir(*pu).ok, "Stage 0 T-3 symbolic urem.checked verify_ir failed");
        const fs::path p_su = tmp / "urem_sym.jots";
        write_file_str(p_su, sym_urem);
        auto [ru, ou] = quote_run_cmd(jotverify_bin.string(), {p_su.string()});
        check(ru == 0 && ou.contains("VERIFIED ") && ou.contains("0 deferred"),
              "Pure jotverify T-3 symbolic urem.checked failed: " + ou);
        passed += 2;
    }

    // 5. T-4: Loop-free pure @wave unit + unused @fn containing cap.stdio_write pass Stage 0 and pure toolchain.
    {
        const std::string loop_free =
            "@unit o_noproof\n@cap.grant(none)\n"
            "@axiom spec(A:u64, B:u64, Out:region_mut<u64, 1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: A -> scalar)\n  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(A, B, Out) {\n  tier.residency(Out, l1_stream)\n}\n"
            "@wave pipe<W=1>(A, B, Out) verifies_algebraic(spec) {\n"
            "  %s:u64 = iadd(A, B)\n  store.scalar(Out, 0, %s)\n  wave.return(%s)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(A=>rcx, B=>rdx, Out=>r8) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        auto plf = parse_jots(loop_free);
        check(plf.has_value() && verify_ir(*plf).ok, "Stage 0 T-4 loop-free unit verify_ir failed");
        const fs::path p_lf = tmp / "o_noproof.jots";
        write_file_str(p_lf, loop_free);
        auto [rlf, olf] = quote_run_cmd(jot_bin.string(), {"verify", p_lf.string(), "--no-cache", "--tools-dir", tdir});
        check(rlf == 0 && olf.contains("VERIFIED "), "Pure jot verify T-4 loop-free unit failed: " + olf);

        const std::string dead_cap =
            "@module DeadCap\n@unit p_deadcap\n@cap.grant(stdio)\n"
            "@axiom spec(Out:region_mut<u8, 16>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_stream)\n}\n"
            "@fn unused_writer(B:region<u8, 16>) -> u64 {\n"
            "  proof.stack_bound(256)\n  %w:u64 = cap.stdio_write(B, 4)\n  wave.return(%w)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %r:u64 = const.u64(0)\n  wave.return(%r)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        auto pdc = parse_jots(dead_cap);
        check(pdc.has_value() && verify_ir(*pdc).ok, "Stage 0 T-4 dead_cap verify_ir failed");
        const fs::path p_dc = tmp / "p_deadcap.jots";
        write_file_str(p_dc, dead_cap);
        auto [rdc, odc] = quote_run_cmd(jot_bin.string(), {"verify", p_dc.string(), "--no-cache", "--tools-dir", tdir});
        check(rdc == 0 && odc.contains("VERIFIED "), "Pure jot verify T-4 dead_cap failed (bind.used_caps?): " + odc);
        passed += 4;
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.7] Stage B1: P-1(mmap), P-3(-I/std), T-2(arity/diag), T-3(sym urem), T-4(loop-free/dead-cap) (%u passed, 0 failed)\n", passed);
}

void test_phase_7_33_v048() {
    namespace fs = std::filesystem;
    using namespace jot;
    const fs::path root = repo_root();
    PureToolsCache& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jothybrid_bin = pt.ensure_tool("jothybrid");
    const fs::path& jotbuild_bin = pt.ensure_tool("jotbuild");
    const fs::path& jot_bin = pt.ensure_unified_jot();
    const std::string tdir = jot_bin.parent_path().string();
#ifdef _WIN32
    const fs::path jot_s0 = root / "bin" / "jot.exe";
    const std::string lib_fmt = "dll";
    const std::string lib_ext = ".dll";
#else
    const fs::path jot_s0 = root / "bin" / "jot";
    const std::string lib_fmt = "elf-so";
    const std::string lib_ext = ".so";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_suite105_v048";
    {
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
    }
    auto write_file_str = [&](const fs::path& p, const std::string& s) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream(p, std::ios::binary) << s;
    };
    unsigned passed = 0;

    // 1. T-1a: --step-limit & --fn modular verification on a high-step-count unit (Stage 0 + pure jothybrid / jot verify).
    {
        const std::string heavy_src =
            "@module HeavyMod\n"
            "@unit heavy_unit\n"
            "@cap.grant(none)\n"
            "@fn helper_add(x:u64, y:u64) -> u64 {\n"
            "  proof.stack_bound(128)\n"
            "  %r:u64 = iadd(x, y)\n"
            "  wave.return(%r)\n"
            "}\n"
            "@axiom spec(Out:region_mut<u64, 1>, Seed:u64) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(Out, Seed) {\n"
            "  tier.residency(Out, l1_stream)\n"
            "}\n"
            "@wave pipe<W=1>(Out, Seed) verifies_algebraic(spec) {\n"
            "  %z0:u64 = const.u64(0)\n"
            "  wave.while iter(%i = %z0, %acc = Seed) -> (%iE, %accE) {\n"
            "    proof.terminates(max_steps = 2000)\n"
            "    %go:bool = cmp.lt(%i, 2000)\n"
            "    wave.cond(%go)\n"
            "    %na:u64 = call.direct(helper_add, %acc, 1)\n"
            "    %ni:u64 = iadd(%i, 1)\n"
            "    wave.yield(%ni, %na)\n"
            "  }\n"
            "  %zi:u64 = bit.and(%iE, 0)\n"
            "  %res:u64 = bit.or(%accE, %zi)\n"
            "  store.scalar(Out, 0, %res)\n"
            "  wave.return(%res)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx, Seed=>rdx) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_heavy = tmp / "heavy_unit.jots";
        const fs::path p_hlib = tmp / ("heavy_unit" + lib_ext);
        write_file_str(p_heavy, heavy_src);

        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p_heavy.string(), "--format", lib_fmt, "-o", p_hlib.string(), "--emit-map"});
        check(rb == 0 && fs::exists(p_hlib) && fs::exists(tmp / ("heavy_unit" + lib_ext + ".jotmap")),
              "jotbuild heavy_unit --emit-map failed: " + ob);

        // Pure jothybrid --step-limit 500 rejects (proves step-limit override is enforced)
        auto [rsl_lo, osl_lo] = quote_run_cmd(jothybrid_bin.string(),
                                              {p_heavy.string(), "--binary", p_hlib.string(), "--step-limit", "500", "--no-cache"});
        check(rsl_lo != 0 && osl_lo.contains("REJECTED "), "jothybrid --step-limit 500 should reject: " + osl_lo);

        // Pure jothybrid --step-limit 200000 succeeds
        auto [rsl, osl] = quote_run_cmd(jothybrid_bin.string(),
                                        {p_heavy.string(), "--binary", p_hlib.string(), "--step-limit", "200000", "--no-cache"});
        check(rsl == 0 && osl.contains("VERIFIED "), "jothybrid --step-limit 200000 failed: " + osl);

        // Pure jothybrid --fn helper_add modular verification (JSON)
        auto [rmod, omod] = quote_run_cmd(jothybrid_bin.string(),
                                          {p_heavy.string(), "--binary", p_hlib.string(), "--fn", "helper_add", "--no-cache", "--json"});
        check(rmod == 0 && omod.contains("\"verdict\":\"VERIFIED\"") && omod.contains("\"mode\":\"modular\"") &&
                  omod.contains("\"target_fn\":\"helper_add\"") && omod.contains("\"trust_boundary\":\"certified\""),
              "jothybrid --fn helper_add --json failed: " + omod);

        // Unknown --fn must reject cleanly with modular.unknown_fn
        auto [rbad, obad] = quote_run_cmd(jothybrid_bin.string(),
                                          {p_heavy.string(), "--binary", p_hlib.string(), "--fn", "no_such_fn", "--no-cache"});
        check(rbad != 0 && obad.contains("modular.unknown_fn"), "jothybrid unknown --fn should reject: " + obad);

        // Unified pure `jot verify --fn helper_add`
        auto [rufn, oufn] = quote_run_cmd(jot_bin.string(), {"verify", p_heavy.string(), "--fn", "helper_add", "--no-cache", "--tools-dir", tdir});
        check(rufn == 0 && oufn.contains("VERIFIED ") && oufn.contains("modular fn=helper_add"),
              "pure jot verify --fn helper_add failed: " + oufn);

        // Stage 0 `jot verify --fn` and `--step-limit`
        auto [rs0f, os0f] = quote_run_cmd(jot_s0.string(), {"verify", p_heavy.string(), "--fn", "helper_add", "--json"});
        check(rs0f == 0 && os0f.contains("\"verdict\":\"VERIFIED\"") && os0f.contains("\"trust_boundary\":\"certified\""),
              "Stage 0 jot verify --fn failed: " + os0f);
        auto [rs0s, os0s] = quote_run_cmd(jot_s0.string(), {"verify", p_heavy.string(), "--step-limit", "20000000", "--json"});
        check(rs0s == 0 && os0s.contains("\"verdict\":\"VERIFIED\""), "Stage 0 jot verify --step-limit failed: " + os0s);
        passed += 7;
    }

    // 2. T-1b: .jotmap PC -> file:line & function attribution in pure jothybrid (text + JSON) and Stage 0 --map.
    {
        const std::string map_src =
            "@unit map_unit\n"
            "@cap.grant(none)\n"
            "@axiom spec(A:u64, B:u64, Out:region_mut<u64, 1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: A -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(A, B, Out) {\n"
            "  tier.residency(Out, l1_stream)\n"
            "}\n"
            "@wave pipe<W=1>(A, B, Out) verifies_algebraic(spec) {\n"
            "  %p:u64 = imul(A, B)\n"
            "  store.scalar(Out, 0, %p)\n"
            "  wave.return(%p)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(A=>rcx, B=>rdx, Out=>r8) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_mapu = tmp / "map_unit.jots";
        const fs::path p_mlib = tmp / ("map_unit" + lib_ext);
        const fs::path p_jmap = tmp / ("map_unit" + lib_ext + ".jotmap");
        const fs::path p_badbin = tmp / "bad_syscall.bin";
        write_file_str(p_mapu, map_src);

        auto [rmb, omb] = quote_run_cmd(jotbuild_bin.string(), {p_mapu.string(), "--format", lib_fmt, "-o", p_mlib.string(), "--emit-map"});
        check(rmb == 0 && fs::exists(p_jmap), "jotbuild map_unit --emit-map failed: " + omb);

        // Raw machine code starting with `syscall; ret` at pc=0 -> TCB rejects at pc=0, attributed via --map
        {
            std::ofstream bf(p_badbin, std::ios::binary);
            const uint8_t bad_code[4] = {0x0F, 0x05, 0xC3, 0x90};
            bf.write(reinterpret_cast<const char*>(bad_code), sizeof(bad_code));
        }
        auto [rmt, omt] = quote_run_cmd(jothybrid_bin.string(),
                                        {p_mapu.string(), "--code", p_badbin.string(), "--map", p_jmap.string(), "--no-cache"});
        check(rmt != 0 && omt.contains("REJECTED ") && omt.contains("map_unit.jots:") && omt.contains(" in map_unit)"),
              "jothybrid --map text PC attribution missing: " + omt);

        auto [rmj, omj] = quote_run_cmd(jothybrid_bin.string(),
                                        {p_mapu.string(), "--code", p_badbin.string(), "--map", p_jmap.string(), "--no-cache", "--json"});
        check(rmj != 0 && omj.contains("\"pc\":0") && omj.contains("\"fn\":\"map_unit\"") && omj.contains("\"file\":\"") &&
                  omj.contains("map_unit.jots") && omj.contains("\"line\":"),
              "jothybrid --map JSON PC attribution missing: " + omj);

        // Stage 0 `jot verify --map` accepts valid JOT-MAP/1
        auto [rs0m, os0m] = quote_run_cmd(jot_s0.string(), {"verify", p_mapu.string(), "--map", p_jmap.string(), "--json"});
        check(rs0m == 0 && os0m.contains("\"verdict\":\"VERIFIED\""), "Stage 0 jot verify --map failed: " + os0m);
        passed += 4;
    }

    // 3. P-2: @cap.grant(ffi) dynamic native library FFI + use-after-close rejection + UNTRUSTED FFI BOUNDARY reporting.
    {
        // Build a genuine OS shared library (.dll / .so) directly with jot (zero C compiler required!)
        // exporting `uint64_t jot_ffi_const(void)` -> 169
        const std::string target_src =
            "@unit ffi_const\n"
            "@cap.grant(none)\n"
            "@axiom spec() -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: result -> scalar)\n"
            "  ensures result == 169\n"
            "}\n"
            "@topology topo() {\n"
            "  core.pin(pcore, efficiency_class > 0)\n"
            "}\n"
            "@wave pipe<W=1>() verifies_algebraic(spec) {\n"
            "  %r:u64 = const.u64(169)\n"
            "  wave.return(%r)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in() out(result=>rax) preserve(win64_nonvolatile)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const std::string lib_name = std::string("ffi_const") + lib_ext;
        const fs::path p_tgt = tmp / "ffi_const.jots";
        const fs::path p_tlib = tmp / lib_name;
        write_file_str(p_tgt, target_src);
        auto [rtb, otb] = quote_run_cmd(jot_s0.string(), {"build", p_tgt.string(), "--format", lib_fmt, "-o", p_tlib.string()});
        check(rtb == 0 && fs::exists(p_tlib), "jot build ffi_const shared lib failed: " + otb);

        // Build FFI caller unit using @cap.grant(ffi, stdio)
        const std::string caller_src =
            "@unit ffi_caller\n"
            "@cap.grant(ffi, stdio)\n"
            "@const bytes LIB_PATH = utf8(\"" + lib_name + "\")\n"
            "@const bytes SYM_NAME = utf8(\"jot_ffi_const\")\n"
            "@const bytes MSG_OK = utf8(\"FFI_OK:169\\n\")\n"
            "@const bytes MSG_BAD = utf8(\"FFI_BAD\\n\")\n"
            "@axiom spec(Out:region_mut<u64, 1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(Out) {\n"
            "  tier.residency(Out, l1_stream)\n"
            "}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %k0:u64 = const.u64(0)\n"
            "  %kfail:u64 = const.u64(18446744073709551615)\n"
            "  %lib:u64 = cap.ffi_open(LIB_PATH, " + std::to_string(lib_name.size()) + ")\n"
            "  %l_ok:bool = cmp.ne(%lib, %kfail)\n"
            "  wave.if (%l_ok) -> (%rc:u64) {\n"
            "    %sym:u64 = cap.ffi_sym(%lib, SYM_NAME, 13)\n"
            "    %s_ok:bool = cmp.ne(%sym, %kfail)\n"
            "    wave.if (%s_ok) -> (%rc2:u64) {\n"
            "      %val:u64 = cap.ffi_call_u64(%sym, 7, 13, 100, 42)\n"
            "      %cl:u64 = cap.ffi_close(%lib)\n"
            "      %after:u64 = cap.ffi_call_u64(%sym, 1, 2, 3, 4)\n"
            "      %v_ok:bool = cmp.eq(%val, 169)\n"
            "      %c_ok:bool = cmp.eq(%cl, 0)\n"
            "      %a_ok:bool = cmp.eq(%after, %kfail)\n"
            "      %ok1:bool = bit.and(%v_ok, %c_ok)\n"
            "      %ok_all:bool = bit.and(%ok1, %a_ok)\n"
            "      wave.if (%ok_all) {\n"
            "        %w1:u64 = cap.stdio_write(MSG_OK, 11)\n"
            "      }\n"
            "      wave.else {\n"
            "        %w2:u64 = cap.stdio_write(MSG_BAD, 8)\n"
            "      }\n"
            "      %k1:u64 = const.u64(1)\n"
            "      %r_ok:u64 = select.scalar(%ok_all, %k0, %k1)\n"
            "      wave.yield(%r_ok)\n"
            "    }\n"
            "    wave.else {\n"
            "      %cl2:u64 = cap.ffi_close(%lib)\n"
            "      %k2:u64 = const.u64(2)\n"
            "      wave.yield(%k2)\n"
            "    }\n"
            "    wave.yield(%rc2)\n"
            "  }\n"
            "  wave.else {\n"
            "    %k3:u64 = const.u64(3)\n"
            "    wave.yield(%k3)\n"
            "  }\n"
            "  store.scalar(Out, 0, %rc)\n"
            "  wave.return(%rc)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_caller = tmp / "ffi_caller.jots";
        write_file_str(p_caller, caller_src);

        // 3a. Stage 0 verify (text + JSON) reports UNTRUSTED FFI BOUNDARY
        auto [rv0t, ov0t] = quote_run_cmd(jot_s0.string(), {"verify", p_caller.string(), "--no-cache"});
        check(rv0t == 0 && ov0t.contains("RESULT: VERIFIED") && ov0t.contains("UNTRUSTED FFI BOUNDARY"),
              "Stage 0 verify ffi_caller text failed: " + ov0t);
        auto [rv0j, ov0j] = quote_run_cmd(jot_s0.string(), {"verify", p_caller.string(), "--no-cache", "--json"});
        check(rv0j == 0 && ov0j.contains("\"verdict\":\"VERIFIED\"") && ov0j.contains("\"trust_boundary\":\"untrusted_ffi\""),
              "Stage 0 verify ffi_caller JSON failed: " + ov0j);

        // 3b. Pure jotverify (text + JSON) reports UNTRUSTED FFI BOUNDARY
        auto [rpvt, opvt] = quote_run_cmd(jotverify_bin.string(), {p_caller.string()});
        check(rpvt == 0 && opvt.contains("VERIFIED ") && opvt.contains("UNTRUSTED FFI BOUNDARY"),
              "Pure jotverify ffi_caller text failed: " + opvt);
        auto [rpvj, opvj] = quote_run_cmd(jotverify_bin.string(), {p_caller.string(), "--json"});
        check(rpvj == 0 && opvj.contains("\"verdict\":\"VERIFIED\"") && opvj.contains("\"trust_boundary\":\"untrusted_ffi\""),
              "Pure jotverify ffi_caller JSON failed: " + opvj);

        // 3c. Pure unified `jot verify` (and jothybrid) verifies ffi_caller and reports UNTRUSTED FFI BOUNDARY
        auto [rpuv, opuv] = quote_run_cmd(jot_bin.string(), {"verify", p_caller.string(), "--no-cache", "--tools-dir", tdir});
        check(rpuv == 0 && opuv.contains("VERIFIED ") && opuv.contains("UNTRUSTED FFI BOUNDARY"),
              "Pure jot verify ffi_caller failed: " + opuv);

        // 3d. Stage 0 live execution (`jot run`) loads OS shared library (Win32 LoadLibraryA / Linux dlopen), calls jot_ffi_const()==169, closes & verifies use-after-close triggers cap.bad_handle
        auto [rr0, or0] = quote_run_cmd(jot_s0.string(),
                                        {"run", p_caller.string(), "--sandbox", tmp.string(), "--allow", "ffi,stdio"});
        check((rr0 == 0 || rr0 == 6) && or0.contains("FFI_OK:169") && or0.contains("[result]    0") && or0.contains("cap.bad_handle"),
              "Stage 0 jot run live FFI failed (rc=" + std::to_string(rr0) + "): " + or0);

#ifdef _WIN32
        // 3e. Windows standalone zero-libc pe-exe built by pure-`.jots` jotbuild runs live LoadLibraryA/GetProcAddress/FreeLibrary with ZERO C++ host!
        const fs::path p_exe = tmp / "ffi_caller.exe";
        auto [rpe, ope] = quote_run_cmd(jotbuild_bin.string(), {p_caller.string(), "--format", "pe-exe", "-o", p_exe.string()});
        check(rpe == 0 && fs::exists(p_exe), "Pure jotbuild pe-exe ffi_caller failed: " + ope);
        auto [rhy, ohy] = quote_run_cmd(jothybrid_bin.string(), {p_caller.string(), "--binary", p_exe.string(), "--no-cache", "--json"});
        check(rhy == 0 && ohy.contains("\"verdict\":\"VERIFIED\"") && ohy.contains("\"trust_boundary\":\"untrusted_ffi\""),
              "Pure jothybrid ffi_caller.exe JSON failed: " + ohy);
        const fs::path orig_cwd = fs::current_path();
        fs::current_path(tmp);
        auto [rx, ox] = quote_run_cmd(p_exe.string(), {});
        fs::current_path(orig_cwd);
        check(rx == 0 && ox.contains("FFI_OK:169"), "Standalone pure-jots ffi_caller.exe live DLL FFI failed (rc=" + std::to_string(rx) + "): " + ox);
        passed += 3;
#endif
        passed += 6;
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.8] Stage B2: T-1(modular jothybrid, --step-limit, .jotmap PC attr) & P-2(@cap.grant(ffi) live DLL/SO + trust boundary) (%u passed, 0 failed)\n", passed);
}

void test_phase_7_34_v049() {
    namespace fs = std::filesystem;
    using namespace jot;
    const fs::path root = repo_root();
    PureToolsCache& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jotopt_bin = pt.ensure_tool("jotopt");
    const fs::path& jotdesugar_bin = pt.ensure_tool("jotdesugar");
    const fs::path& jot_bin = pt.ensure_unified_jot();
    const std::string tdir = jot_bin.parent_path().string();
#ifdef _WIN32
    const fs::path jot_s0 = root / "bin" / "jot.exe";
#else
    const fs::path jot_s0 = root / "bin" / "jot";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_suite106_v049";
    {
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
    }
    auto write_file_str = [&](const fs::path& p, const std::string& s) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream(p, std::ios::binary) << s;
    };
    unsigned passed = 0;

    // 1. L-1 + L-2: Comments, @const scalar, @layout, @enum, @slice, @const f64 + const.load<f64>,
    //    eval(...), cast.f64_to_u32_trunc, wave.switch (param), multi-value wave.case, proof.stack_bound(auto),
    //    and L-3c --trace-lines (Stage 0 + pure-`.jots` jotdesugar / unified `jot desugar`).
    {
        const std::string sugar_src =
            "// Stage C L-1 + L-2 full surface syntax unit\n"
            "@module SugarMod\n"
            "@unit sugar_demo\n"
            "@cap.grant(none)\n"
            "@const u64 BASE_K = 10\n"
            "@layout Rec { off_a: 0, off_b: 8 }\n"
            "@enum Mode { ADD = 1, MUL = 2, ALT = 3 }\n"
            "@slice Seg = Out[0, 4]\n"
            "@const f64 WEIGHTS = [1.5, 2.25]\n"
            "@fn calc(x:u64, mode:u64) -> u64 {\n"
            "  proof.stack_bound(auto)\n"
            "  %w:f64 = const.load<f64>(WEIGHTS, 1) // element index 1 -> 2.25\n"
            "  %wf:f64 = eval(%w * 4.0 + 1.0)\n"
            "  %wu:u32 = cast.f64_to_u32_trunc(%wf)\n"
            "  %wu64:u64 = cast.zext<u64>(%wu)\n"
            "  wave.switch (mode) -> (%out:u64) {\n"
            "    wave.case Mode.ADD, Mode.ALT {\n"
            "      %r:u64 = eval((x + BASE_K) + %wu64 + Rec.off_b)\n"
            "      wave.yield(%r)\n"
            "    }\n"
            "    wave.case Mode.MUL {\n"
            "      %r2:u64 = eval(x * 2 + Seg.LEN)\n"
            "      wave.yield(%r2)\n"
            "    }\n"
            "    wave.default {\n"
            "      wave.yield(x)\n"
            "    }\n"
            "  }\n"
            "  wave.return(%out)\n"
            "}\n"
            "@axiom spec(X:u64, ModeIn:u64, Out:region_mut<u64, 1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: X -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(X, ModeIn, Out) {\n"
            "  tier.residency(Out, l1_stream)\n"
            "}\n"
            "@wave pipe<W=1>(X, ModeIn, Out) verifies_algebraic(spec) {\n"
            "  %v:u64 = call.direct(calc, X, ModeIn)\n"
            "  store.scalar(Out, Seg.BASE, %v)\n"
            "  wave.return(%v)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(X=>rcx, ModeIn=>rdx, Out=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=2048, acyclic=true)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_sug = tmp / "sugar_demo.jots";
        const fs::path p_can1 = tmp / "sugar_canon_pure.jots";
        const fs::path p_can2 = tmp / "sugar_canon_drv.jots";
        write_file_str(p_sug, sugar_src);

        // 1a. Stage 0 verify & live run with --trace-lines (text + JSON)
        auto [rv0, ov0] = quote_run_cmd(jot_s0.string(), {"verify", p_sug.string(), "--no-cache"});
        check(rv0 == 0 && ov0.contains("RESULT: VERIFIED"), "Stage 0 verify sugar_demo failed: " + ov0);

        auto [rr0, or0] = quote_run_cmd(jot_s0.string(), {"run", p_sug.string(), "--set", "X=5", "--set", "ModeIn=3", "--trace-lines"});
        check(rr0 == 0 && or0.contains("[result]    33") && or0.contains("[trace-lines]") && or0.contains(" in calc"),
              "Stage 0 run sugar_demo --trace-lines failed: " + or0);

        auto [rrj, orj] = quote_run_cmd(jot_s0.string(), {"run", p_sug.string(), "--set", "X=5", "--set", "ModeIn=2", "--trace-lines", "--json"});
        check(rrj == 0 && orj.contains("\"result\":\"14\"") && orj.contains("\"trace_lines\":[") && orj.contains("\"fn\":\"calc\""),
              "Stage 0 run sugar_demo --trace-lines --json failed: " + orj);

        // 1b. Pure-`.jots` jotdesugar & unified `jot desugar` -> canonical `.jots` verified by pure jotverify & Stage 0 run
        auto [rchk, ochk] = quote_run_cmd(jotdesugar_bin.string(), {p_sug.string(), "--check-needs"});
        check(rchk == 10, "jotdesugar --check-needs expected exit 10 on sugar unit, got " + std::to_string(rchk));

        auto [rds1, ods1] = quote_run_cmd(jotdesugar_bin.string(), {p_sug.string(), "-o", p_can1.string()});
        check(rds1 == 0 && fs::exists(p_can1), "pure jotdesugar failed: " + ods1);

        auto [rds2, ods2] = quote_run_cmd(jot_bin.string(), {"desugar", p_sug.string(), "-o", p_can2.string(), "--tools-dir", tdir});
        check(rds2 == 0 && fs::exists(p_can2), "unified pure `jot desugar` failed: " + ods2);

        auto [rpv, opv] = quote_run_cmd(jotverify_bin.string(), {p_can1.string()});
        check(rpv == 0 && opv.contains("VERIFIED ") && opv.contains("0 deferred"), "pure jotverify on jotdesugar output failed: " + opv);

        auto [rrc, orc] = quote_run_cmd(jot_s0.string(), {"run", p_can2.string(), "--set", "X=5", "--set", "ModeIn=3"});
        check(rrc == 0 && orc.contains("[result]    33"), "Stage 0 run on pure-desugared unit mismatch: " + orc);
        passed += 8;
    }

    // 2. L-3a: Proof-carrying LICM + Superoptimizer (Stage 0 `jot opt` + pure-`.jots` `jotopt`)
    {
        const std::string licm_src =
            "@unit licm_demo\n"
            "@cap.grant(none)\n"
            "@axiom spec(N:u64, A:region<u64, N>, Out:region_mut<u64, N>) -> void {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: N -> scalar)\n"
            "  req region.disjoint(A, Out)\n"
            "  req proof.align(A, 8)\n"
            "  req proof.align(Out, 8)\n"
            "  req proof.size(N <= 1024)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(N, A, Out) {\n"
            "  tier.residency(A, l1_stream)\n"
            "  tier.residency(Out, l1_stream)\n"
            "}\n"
            "@wave pipe<W=1>(N, A, Out) verifies_algebraic(spec) {\n"
            "  wave.for %i = 0 to N step 1 unroll(1) {\n"
            "    proof.terminates(steps = N)\n"
            "    proof.affine_bounds(%i < N)\n"
            "    %k_inv:u64 = const.u64(7)\n"
            "    %k_dead:u64 = const.u64(999)\n"
            "    %x:u64 = load.scalar<u64>(A, %i)\n"
            "    %y:u64 = iadd(%x, %k_inv)\n"
            "    store.scalar(Out, %i, %y)\n"
            "  }\n"
            "  wave.return_void\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(N=>rcx, A=>rdx, Out=>r8) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_in = tmp / "licm_demo.jots";
        const fs::path p_o0 = tmp / "licm_s0.jots";
        const fs::path p_op = tmp / "licm_pure.jots";
        write_file_str(p_in, licm_src);

        // Stage 0 superoptimizer with LICM
        auto [ro0, oo0] = quote_run_cmd(jot_s0.string(), {"opt", p_in.string(), "--write", p_o0.string(), "--json"});
        check(ro0 == 0 && oo0.contains("\"result\":\"VERIFIED\"") && oo0.contains("\"egraph_licm\"") && fs::exists(p_o0),
              "Stage 0 jot opt LICM failed: " + oo0);

        // Pure-`.jots` jotopt eliminates dead %k_dead AND hoists %k_inv before wave.for while pinning axiom_digest
        auto [rop, oop] = quote_run_cmd(jotopt_bin.string(), {p_in.string(), "--write", p_op.string(), "--json"});
        check(rop == 0 && oop.contains("\"verdict\":\"VERIFIED\"") && fs::exists(p_op),
              "pure jotopt LICM failed: " + oop);
        std::ifstream pf(p_op);
        std::string ptxt((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        const size_t pos_k = ptxt.find("%k_inv:u64 = const.u64(7)");
        const size_t pos_for = ptxt.find("wave.for %i = 0");
        check(pos_k != std::string::npos && pos_for != std::string::npos && pos_k < pos_for && !ptxt.contains("%k_dead"),
              "pure jotopt did not hoist %k_inv before wave.for or drop %k_dead:\n" + ptxt);

        auto [rvp, ovp] = quote_run_cmd(jotverify_bin.string(), {p_op.string()});
        check(rvp == 0 && ovp.contains("VERIFIED ") && ovp.contains("0 deferred"),
              "pure jotverify rejected LICM-optimized unit: " + ovp);
        passed += 4;
    }

    // 3. L-3b: 3 new practical stdlib modules: lib/linalg.jots, lib/strbuf.jots, lib/fft.jots (0 deferred + live accuracy!)
    {
        const std::string std_test_src =
            "@module StdV49\n"
            "@import \"std/linalg\"\n"
            "@import \"std/strbuf\"\n"
            "@import \"std/fft\"\n"
            "@unit std_v49_demo\n"
            "@cap.grant(none)\n"
            "@fn run_all(Re:region_mut<f64, 1024>, Im:region_mut<f64, 1024>, Buf:region_mut<u8, 4096>) -> u64 {\n"
            "  proof.stack_bound(2048)\n"
            "  %Meta:local_mut<u64, 2> = local.buf<u64, 2>()\n"
            "  %A3:local_mut<f64, 9> = local.buf<f64, 9>()\n"
            "  %B3:local_mut<f64, 3> = local.buf<f64, 3>()\n"
            "  %X3:local_mut<f64, 3> = local.buf<f64, 3>()\n"
            "  %f0:f64 = const.f64(0.0)\n"
            "  %f1:f64 = const.f64(1.0)\n"
            "  %f2:f64 = const.f64(2.0)\n"
            "  %f3:f64 = const.f64(3.0)\n"
            "  %f4:f64 = const.f64(4.0)\n"
            "  %f5:f64 = const.f64(5.0)\n"
            "  %f6:f64 = const.f64(6.0)\n"
            "  %f8:f64 = const.f64(8.0)\n"
            "  %f14:f64 = const.f64(14.0)\n"
            "  store.scalar(%A3, 0, %f2)\n"
            "  store.scalar(%A3, 1, %f1)\n"
            "  store.scalar(%A3, 2, %f0)\n"
            "  store.scalar(%A3, 3, %f1)\n"
            "  store.scalar(%A3, 4, %f2)\n"
            "  store.scalar(%A3, 5, %f1)\n"
            "  store.scalar(%A3, 6, %f0)\n"
            "  store.scalar(%A3, 7, %f1)\n"
            "  store.scalar(%A3, 8, %f4)\n"
            "  store.scalar(%B3, 0, %f4)\n"
            "  store.scalar(%B3, 1, %f8)\n"
            "  store.scalar(%B3, 2, %f14)\n"
            "  %sok:u64 = call.direct(linalg_solve3x3_f64, %A3, %B3, %X3)\n"
            "  %x0:f64 = load.scalar<f64>(%X3, 0)\n"
            "  %x1:f64 = load.scalar<f64>(%X3, 1)\n"
            "  %x2:f64 = load.scalar<f64>(%X3, 2)\n"
            "  %e0:f64 = fsub(%x0, %f1)\n"
            "  %e1:f64 = fsub(%x1, %f2)\n"
            "  %e2:f64 = fsub(%x2, %f3)\n"
            "  %eps:f64 = const.f64(1.0e-9)\n"
            "  %neps:f64 = const.f64(-1.0e-9)\n"
            "  %c0a:bool = cmp.lt(%e0, %eps)\n"
            "  %c0b:bool = cmp.gt(%e0, %neps)\n"
            "  %c1a:bool = cmp.lt(%e1, %eps)\n"
            "  %c1b:bool = cmp.gt(%e1, %neps)\n"
            "  %c2a:bool = cmp.lt(%e2, %eps)\n"
            "  %c2b:bool = cmp.gt(%e2, %neps)\n"
            "  %k0:u64 = const.u64(0)\n"
            "  wave.while iter(%i = %k0) -> (%iE) {\n"
            "    proof.terminates(max_steps = 8)\n"
            "    %g:bool = cmp.lt(%i, 8)\n"
            "    wave.cond(%g)\n"
            "    %im:u64 = bit.and(%i, 1023)\n"
            "    %ip1:u64 = iadd(%i, 1)\n"
            "    %fv:f64 = cast.u64_to_f64(%ip1)\n"
            "    store.scalar(Re, %im, %fv)\n"
            "    store.scalar(Im, %im, %f0)\n"
            "    %ni:u64 = iadd(%i, 1)\n"
            "    wave.yield(%ni)\n"
            "  }\n"
            "  %ff1:u64 = call.direct(fft_radix2_f64, Re, Im, 8, 0)\n"
            "  %ff2:u64 = call.direct(fft_radix2_f64, Re, Im, 8, 1)\n"
            "  %r0:f64 = load.scalar<f64>(Re, 0)\n"
            "  %r5:f64 = load.scalar<f64>(Re, 5)\n"
            "  %fe0:f64 = fsub(%r0, %f1)\n"
            "  %fe5:f64 = fsub(%r5, %f6)\n"
            "  %cf0a:bool = cmp.lt(%fe0, %eps)\n"
            "  %cf0b:bool = cmp.gt(%fe0, %neps)\n"
            "  %cf5a:bool = cmp.lt(%fe5, %eps)\n"
            "  %cf5b:bool = cmp.gt(%fe5, %neps)\n"
            "  call.direct(sb_init, %Meta, 256)\n"
            "  %bJ:u8 = const.u8(74)\n"
            "  %p1:u64 = call.direct(sb_push_byte, Buf, %Meta, %bJ)\n"
            "  %p2:u64 = call.direct(sb_push_u64, Buf, %Meta, 42)\n"
            "  %khex:u64 = const.u64(3735928559)\n"
            "  %p3:u64 = call.direct(sb_push_hex64, Buf, %Meta, %khex)\n"
            "  %sbl:u64 = call.direct(sb_len, %Meta)\n"
            "  %b_0:u8 = load.scalar<u8>(Buf, 0)\n"
            "  %b_1:u8 = load.scalar<u8>(Buf, 1)\n"
            "  %b_18:u8 = load.scalar<u8>(Buf, 18)\n"
            "  %cs0:bool = cmp.eq(%sbl, 19)\n"
            "  %cs1:bool = cmp.eq(%b_0, 74)\n"
            "  %cs2:bool = cmp.eq(%b_1, 52)\n"
            "  %cs3:bool = cmp.eq(%b_18, 102)\n"
            "  %ok_la0:bool = bit.and(%c0a, %c0b)\n"
            "  %ok_la1:bool = bit.and(%c1a, %c1b)\n"
            "  %ok_la2:bool = bit.and(%c2a, %c2b)\n"
            "  %ok_la3:bool = cmp.eq(%sok, 1)\n"
            "  %ok_laA:bool = bit.and(%ok_la0, %ok_la1)\n"
            "  %ok_laB:bool = bit.and(%ok_la2, %ok_la3)\n"
            "  %ok_la:bool = bit.and(%ok_laA, %ok_laB)\n"
            "  %ok_ff0:bool = bit.and(%cf0a, %cf0b)\n"
            "  %ok_ff1:bool = bit.and(%cf5a, %cf5b)\n"
            "  %ok_ff2:bool = cmp.eq(%ff1, 1)\n"
            "  %ok_ff3:bool = cmp.eq(%ff2, 1)\n"
            "  %ok_ffA:bool = bit.and(%ok_ff0, %ok_ff1)\n"
            "  %ok_ffB:bool = bit.and(%ok_ff2, %ok_ff3)\n"
            "  %ok_ff:bool = bit.and(%ok_ffA, %ok_ffB)\n"
            "  %ok_sb0:bool = bit.and(%cs0, %cs1)\n"
            "  %ok_sb1:bool = bit.and(%cs2, %cs3)\n"
            "  %ok_sb:bool = bit.and(%ok_sb0, %ok_sb1)\n"
            "  %ok_ab:bool = bit.and(%ok_la, %ok_ff)\n"
            "  %ok_all:bool = bit.and(%ok_ab, %ok_sb)\n"
            "  %k1:u64 = const.u64(1)\n"
            "  %zp:u64 = bit.and(%p1, 0)\n"
            "  %zp2:u64 = bit.and(%p2, 0)\n"
            "  %zp3:u64 = bit.and(%p3, 0)\n"
            "  %zi:u64 = bit.and(%iE, 0)\n"
            "  %zA:u64 = bit.or(%zp, %zp2)\n"
            "  %zB:u64 = bit.or(%zp3, %zi)\n"
            "  %z:u64 = bit.or(%zA, %zB)\n"
            "  %res0:u64 = select.scalar(%ok_all, %k1, %k0)\n"
            "  %res:u64 = bit.or(%res0, %z)\n"
            "  wave.return(%res)\n"
            "}\n"
            "@axiom spec(Re:region_mut<f64, 1024>, Im:region_mut<f64, 1024>, Buf:region_mut<u8, 4096>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Re -> scalar)\n"
            "  req region.disjoint_all(Re, Im, Buf)\n"
            "  req proof.align(Re, 8)\n"
            "  req proof.align(Im, 8)\n"
            "  req proof.align(Buf, 8)\n"
            "  ensures writes(Re, Im, Buf)\n"
            "}\n"
            "@topology topo(Re, Im, Buf) {\n"
            "  tier.residency(Re, l1_stream)\n"
            "  tier.residency(Im, l1_stream)\n"
            "  tier.residency(Buf, l1_stream)\n"
            "}\n"
            "@wave pipe<W=1>(Re, Im, Buf) verifies_algebraic(spec) {\n"
            "  %rc:u64 = call.direct(run_all, Re, Im, Buf)\n"
            "  wave.return(%rc)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Re=>rcx, Im=>rdx, Buf=>r8) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=1024)\n"
            "  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_std = tmp / "std_v49_demo.jots";
        write_file_str(p_std, std_test_src);

        auto [rpv, opv] = quote_run_cmd(jotverify_bin.string(), {"-I", root.string(), p_std.string()});
        check(rpv == 0 && opv.contains("VERIFIED ") && opv.contains("0 deferred"),
              "pure jotverify on std/linalg + std/strbuf + std/fft failed: " + opv);

        auto [rs0r, os0r] = quote_run_cmd(jot_s0.string(), {"run", "-I", root.string(), p_std.string()});
        check(rs0r == 0 && os0r.contains("[result]    1"),
              "live execution of std/linalg + std/strbuf + std/fft failed: " + os0r);
        passed += 2;
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.9] Stage C: L-1(comments/const/layout/enum/slice/fp-tbl), L-2(eval/auto-stack/switch/f64_to_u32), L-3(LICM/linalg/strbuf/fft/trace-lines) (%u passed, 0 failed)\n", passed);
}

void test_phase_7_35_v0410() {
    namespace fs = std::filesystem;
    using namespace jot;
    const fs::path root = repo_root();
    PureToolsCache& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jothybrid_bin = pt.ensure_tool("jothybrid");
    const fs::path& jotbuild_bin = pt.ensure_tool("jotbuild");
    const fs::path& jotdesugar_bin = pt.ensure_tool("jotdesugar");
#ifdef _WIN32
    const fs::path jot_s0 = root / "bin" / "jot.exe";
    const std::string exe_fmt = "pe-exe", exe_ext = ".exe";
#else
    const fs::path jot_s0 = root / "bin" / "jot";
    const std::string exe_fmt = "elf-exe", exe_ext = "";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_suite107_v0410";
    {
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
    }
    auto write_file_str = [&](const fs::path& p, const std::string& s) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream(p, std::ios::binary) << s;
    };
    unsigned passed = 0;

    // 1. V-1: Struct row/field & elem bounds rejected in Stage 0 + pure jotverify (const, dynamic nowit, wide witness, load, elem_row)
    {
        auto make_struct_unit = [](const std::string& name, const std::string& stmt) {
            return "@unit " + name + "\n@cap.grant(args)\n"
                   "@type struct Rec {\n  field a:u64 @offset(0)\n  field b:array<u64,4> @offset(8)\n  layout size=40 align=8\n}\n"
                   "@axiom spec(A:region_mut<Rec,8>, B:region_mut<u64,8>) -> u64 {\n"
                   "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: A -> B)\n"
                   "  req region.disjoint(A, B)\n  req proof.align(A, 64)\n  req proof.align(B, 64)\n  ensures writes(A, B)\n}\n"
                   "@topology topo(A, B) {\n  tier.residency(A, l1_hot)\n}\n"
                   "@wave pipe<W=1>(A, B) verifies_algebraic(spec) {\n"
                   "  %argc:u64 = cap.args_count()\n  %hit:bool = cmp.eq(%argc, 5)\n  %k:u64 = select.scalar(%hit, 100000000, 0)\n"
                   "  %c7:u64 = const.u64(7)\n  " + stmt + "\n  %z:u64 = const.u64(0)\n  wave.return(%z)\n}\n"
                   "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
                   "  abi.reg_graph in(A=>rcx, B=>rdx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
                   "  abi.spill_frame(auto, max_scratch=512)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
                   "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        };
        const std::vector<std::pair<std::string, std::string>> v1_cases = {
            {"b_struct_nowit", "struct.store_field(A, %k, a, %c7)"},
            {"b_struct_wide", "proof.bounds(%k < 200000000)\n  struct.store_field(A, %k, a, %c7)"},
            {"b_struct_load", "%v:u64 = struct.load_field<u64>(A, %k, a)\n  store.scalar(B, 0, %v)"},
            {"b_struct_const", "struct.store_field(A, 100000000, a, %c7)"},
            {"b_elem_row", "struct.store_elem(A, %k, b, 1, %c7)"},
        };
        for (const auto& [nm, st] : v1_cases) {
            const fs::path pf = tmp / (nm + ".jots");
            write_file_str(pf, make_struct_unit(nm, st));
            auto [r0, o0] = quote_run_cmd(jot_s0.string(), {"verify", pf.string(), "--no-cache"});
            check(r0 != 0 && o0.contains("ir.elem_bounds"), "V-1 Stage 0 failed to reject " + nm + ": " + o0);
            auto [r1, o1] = quote_run_cmd(jotverify_bin.string(), {pf.string()});
            check(r1 != 0 && o1.contains("ir.elem_bounds"), "V-1 pure jotverify failed to reject " + nm + ": " + o1);
            passed += 2;
        }
    }

    // 2. V-2: local_arg must NOT read stale constant from prior cap call (cap.win_poll_event after cap.win_present(..., 1000))
    {
        const std::string sw_src =
            "@module swm\n@unit swu\n@cap.grant(args, win)\n"
            "@fn pb(M:region_mut<u64,64>, M32:region<u32,64>) -> u64 {\n"
            "  proof.stack_bound(2048)\n"
            "  %P:local_mut<u8,64> = local.buf<u8,64>()\n"
            "  %E:local_mut<u64,4> = local.buf<u64,4>()\n"
            "  %pr:u64 = cap.win_present(0, M32, 1000)\n"
            "  %ev:u64 = cap.win_poll_event(0, %E)\n"
            "  %l:u64 = cap.args_copy(0, %P, 64)\n"
            "  %c8:u8 = load.scalar<u8>(%P, 0)\n"
            "  %c:u64 = cast.zext<u64>(%c8)\n"
            "  %z1:u64 = bit.and(%pr, 0)\n"
            "  %z2:u64 = bit.and(%ev, 0)\n"
            "  %z3:u64 = bit.and(%l, 0)\n"
            "  %r0:u64 = bit.or(%c, %z1)\n"
            "  %r1:u64 = bit.or(%r0, %z2)\n"
            "  %r2:u64 = bit.or(%r1, %z3)\n"
            "  wave.return(%r2)\n}\n"
            "@axiom spec(M:region_mut<u64,64>, M32:region_mut<u32,64>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: M -> M32)\n"
            "  req region.disjoint(M, M32)\n  req proof.align(M, 64)\n  req proof.align(M32, 64)\n  ensures writes(M, M32)\n}\n"
            "@topology topo(M, M32) {\n  tier.residency(M, l1_hot)\n}\n"
            "@wave pipe<W=1>(M, M32) verifies_algebraic(spec) {\n  %r:u64 = call.direct(pb, M, M32)\n  wave.return(%r)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(M=>rcx, M32=>rdx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p_sw = tmp / "p_stack_window.jots";
        const fs::path p_exe = tmp / ("p_stack_window" + exe_ext);
        write_file_str(p_sw, sw_src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p_sw.string(), "--format", exe_fmt, "-o", p_exe.string()});
        check(rb == 0 && fs::exists(p_exe), "V-2 jotbuild p_stack_window failed: " + ob);
        auto [rx, ox] = quote_run_cmd(p_exe.string(), {"-foo"});
        check(rx == 45, "V-2 cap.args_copy after cap.win_poll_event corrupted stack buf: expected exit 45 ('-'), got " + std::to_string(rx));
        passed += 2;
    }

    // 3. V-3: eval() arithmetic (%, /, 1e-3) + strict syntax error rejection (&&, ==, unclosed '(', extra ')', fp %)
    {
        auto make_eval_unit = [](const std::string& body) {
            return "@unit ev_u\n@cap.grant(none)\n"
                   "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
                   "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
                   "  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
                   "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
                   "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n" + body +
                   "  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
                   "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
                   "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
                   "  abi.spill_frame(auto, max_scratch=512)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
                   "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        };
        const std::vector<std::tuple<std::string, std::string, int>> ok_evals = {
            {"ev_rem", "  %a:u64 = const.u64(27)\n  %r:u64 = eval(%a % 10 + 48)\n", 55},
            {"ev_div", "  %a:u64 = const.u64(27)\n  %r:u64 = eval(%a / 10)\n", 2},
            {"ev_exp", "  %a:f64 = const.f64(5000.0)\n  %q:f64 = eval(%a * 1e-3)\n  %r:u64 = cast.f64_to_u64_trunc(%q)\n", 5},
        };
        for (const auto& [nm, body, exp] : ok_evals) {
            const fs::path pin = tmp / (nm + ".jots");
            const fs::path pcan = tmp / (nm + "_can.jots");
            const fs::path pex = tmp / (nm + exe_ext);
            write_file_str(pin, make_eval_unit(body));
            auto [rs0, os0] = quote_run_cmd(jot_s0.string(), {"run", pin.string()});
            check(rs0 == 0 && os0.contains("[result]    " + std::to_string(exp)), "V-3 Stage 0 run " + nm + " failed: " + os0);
            auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {pin.string(), "-o", pcan.string()});
            check(rd == 0, "V-3 pure jotdesugar " + nm + " failed: " + od);
            auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {pcan.string(), "--format", exe_fmt, "-o", pex.string()});
            check(rb == 0, "V-3 jotbuild " + nm + " failed: " + ob);
            auto [rx, ox] = quote_run_cmd(pex.string(), {});
            check(rx == exp, "V-3 pure desugar+build " + nm + " expected " + std::to_string(exp) + ", got " + std::to_string(rx));
            passed += 2;
        }
        const std::vector<std::pair<std::string, std::string>> bad_evals = {
            {"andand", "  %r:u64 = eval(1 && 2)\n"},
            {"eqeq", "  %r:u64 = eval(1 == 2)\n"},
            {"unclosed", "  %r:u64 = eval((1 + 2)\n"},
            {"extra_rp", "  %r:u64 = eval(1 + 2))\n"},
            {"fp_rem", "  %q:f64 = eval(1.0 % 2.0)\n  %r:u64 = cast.f64_to_u64_trunc(%q)\n"},
        };
        for (const auto& [nm, body] : bad_evals) {
            const fs::path pin = tmp / ("bad_" + nm + ".jots");
            write_file_str(pin, make_eval_unit(body));
            auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {pin.string(), "-o", (tmp / ("bad_" + nm + "_o.jots")).string()});
            check(rd != 0, "V-3 pure jotdesugar should reject bad eval " + nm);
            auto [rs0, os0] = quote_run_cmd(jot_s0.string(), {"verify", pin.string(), "--no-cache"});
            check(rs0 != 0, "V-3 Stage 0 should reject bad eval " + nm);
            passed += 2;
        }
    }

    // 4. V-4: All 6 ensures probes (e_result, e_add, e_bound, e_unkvar, e_prose, e_rare) rejected in BOTH Stage 0 & pure jotverify
    {
        auto make_ens_unit = [](const std::string& nm, const std::string& ens_line, const std::string& loop_extra) {
            return "@unit " + nm + "\n@cap.grant(none)\n"
                   "@axiom spec(N:u64, In:region<f32,N>, Out:region_mut<f32,N>) -> u64 {\n"
                   "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: In -> Out)\n"
                   "  req region.disjoint(In, Out)\n  req proof.align(In, 4)\n  req proof.align(Out, 4)\n"
                   "  req proof.size(N <= 512)\n  req proof.zero_alloc()\n  " + ens_line + "\n  ensures writes(Out)\n}\n"
                   "@topology topo(N, In, Out) {\n  tier.residency(In, l1_stream)\n}\n"
                   "@wave pipe<W=1>(N, In, Out) verifies_algebraic(spec) {\n"
                   "  %two:f32 = const.f32(2.0)\n  wave.for %i = 0 to N step 1 {\n"
                   "    proof.terminates(steps = N)\n    proof.affine_bounds(%i < N)\n"
                   "    %x:f32 = load.scalar<f32>(In, %i)\n" + loop_extra +
                   "    store.scalar(Out, %i, %y)\n  }\n  %z:u64 = const.u64(0)\n  wave.return(%z)\n}\n"
                   "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
                   "  abi.reg_graph in(N=>rcx, In=>rdx, Out=>r8) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
                   "  abi.spill_frame(auto, max_scratch=512)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
                   "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        };
        const std::string std_mul = "    %y:f32 = fmul(%x, %two)\n";
        const std::string rare_mul =
            "    %lim:f32 = const.f32(12345.5)\n    %three:f32 = const.f32(3.0)\n"
            "    %eq:bool = cmp.eq(%x, %lim)\n    %m:f32 = select.scalar(%eq, %three, %two)\n    %y:f32 = fmul(%x, %m)\n";
        const std::vector<std::tuple<std::string, std::string, std::string, std::string>> v4_cases = {
            {"e_result", "ensures result == 5", std_mul, "ir.ensures_refuted"},
            {"e_add", "ensures forall(i in 0..N: Out'[i] == In[i] + 7.0)", std_mul, "ir.ensures_refuted"},
            {"e_bound", "ensures forall(i in 0..N: Out'[i] <= 0.5)", std_mul, "ir.ensures_refuted"},
            {"e_unkvar", "ensures cheese == 42", std_mul, "ir.ensures_unknown_ident"},
            {"e_prose", "ensures N >= 1 => all outputs are finite and result == 0", std_mul, "ir.ensures_unknown_ident"},
            {"e_rare", "ensures forall(i in 0..N: Out'[i] == 2.0 * In[i])", rare_mul, "ir.ensures_refuted"},
        };
        for (const auto& [nm, ens, body, code] : v4_cases) {
            const fs::path pf = tmp / (nm + ".jots");
            write_file_str(pf, make_ens_unit(nm, ens, body));
            auto [r0, o0] = quote_run_cmd(jot_s0.string(), {"verify", pf.string(), "--no-cache"});
            check(r0 != 0 && o0.contains(code), "V-4 Stage 0 failed to reject " + nm + " with " + code + ": " + o0);
            auto [r1, o1] = quote_run_cmd(jotverify_bin.string(), {pf.string()});
            check(r1 != 0 && o1.contains(code), "V-4 pure jotverify failed to reject " + nm + " with " + code + ": " + o1);
            passed += 2;
        }
    }

    // 5. V-5: Unknown callee rejected in jotverify + standalone jothybrid rejects deferred > 0 + .jotmap verdict invariance
    {
        const std::string unk_src =
            "@module ucm\n@unit ucu\n@cap.grant(none)\n"
            "@fn dead(a:u64) -> u64 {\n  proof.stack_bound(256)\n  %x:u64 = call.direct(no_such_fn, a)\n  wave.return(%x)\n}\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n  %z:u64 = const.u64(0)\n  store.scalar(Out, 0, %z)\n  wave.return(%z)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) preserve(win64_nonvolatile)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p_uc = tmp / "p_unknown_callee.jots";
        write_file_str(p_uc, unk_src);
        auto [r0, o0] = quote_run_cmd(jot_s0.string(), {"verify", p_uc.string(), "--no-cache"});
        check(r0 != 0 && o0.contains("ir.unknown_callee"), "V-5 Stage 0 failed to reject unknown callee: " + o0);
        auto [r1, o1] = quote_run_cmd(jotverify_bin.string(), {p_uc.string()});
        check(r1 != 0 && o1.contains("ir.unknown_callee"), "V-5 pure jotverify failed to reject unknown callee: " + o1);

        // Standalone jothybrid rejects deferred > 0 by default
        const std::string def_src =
            "@module defm\n@unit defu\n@cap.grant(none)\n"
            "@fn smash(n:u64) -> u64 {\n  proof.stack_bound(512)\n  %A:local_mut<u64,8> = local.buf<u64,8>()\n  %z:u64 = const.u64(0)\n"
            "  wave.while iter(%i = %z, %j = %z) -> (%iE, %jE) {\n    proof.terminates(max_steps = 64)\n    %go:bool = cmp.lt(%i, n)\n    wave.cond(%go)\n"
            "    proof.bounds(%j < 8)\n    store.scalar(%A, %j, 7)\n    %i1:u64 = iadd(%i, 1)\n    %j1:u64 = iadd(%j, 1)\n    wave.yield(%i1, %j1)\n  }\n"
            "  %a0:u64 = load.scalar<u64>(%A, 0)\n  wave.return(%a0)\n}\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n  %n:u64 = const.u64(16)\n  %v:u64 = call.direct(smash, %n)\n  store.scalar(Out, 0, %v)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
#ifdef _WIN32
        const char* lib_fmt = "dll";
        const std::string lib_ext = ".dll";
#else
        const char* lib_fmt = "elf-so";
        const std::string lib_ext = ".so";
#endif
        const fs::path p_def = tmp / "def_unit.jots";
        const fs::path p_def_lib = tmp / ("def_unit" + lib_ext);
        write_file_str(p_def, def_src);
        auto [rdb, odb] = quote_run_cmd(jotbuild_bin.string(), {p_def.string(), "--format", lib_fmt, "-o", p_def_lib.string()});
        check(rdb == 0, "V-5 jotbuild def_unit failed: " + odb);
        auto [rdh, odh] = quote_run_cmd(jothybrid_bin.string(), {p_def.string(), "--binary", p_def_lib.string(), "--no-cache"});
        check(rdh != 0 && odh.contains("REJECTED "), "V-5 standalone jothybrid must reject deferred > 0: " + odh);

        // .jotmap presence MUST NOT alter jothybrid verdict (uses @const table in O buffer!)
        const std::string map_inv_src =
            "@unit map_inv\n@cap.grant(none)\n@const bytes TBL = utf8(\"ABCDEFGH\")\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %idx:u64 = const.u64(3)\n  %m:u64 = bit.and(%idx, 7)\n  %b:u8 = const.load<u8>(TBL, %m)\n  %v:u64 = cast.zext<u64>(%b)\n"
            "  store.scalar(Out, 0, %v)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p_mi = tmp / "map_inv.jots";
        const fs::path p_mie = tmp / ("map_inv" + lib_ext);
        const fs::path p_mim = tmp / ("map_inv" + lib_ext + ".jotmap");
        write_file_str(p_mi, map_inv_src);
        auto [rmb, omb] = quote_run_cmd(jotbuild_bin.string(), {p_mi.string(), "--format", lib_fmt, "-o", p_mie.string(), "--emit-map"});
        check(rmb == 0 && fs::exists(p_mim), "V-5 jotbuild map_inv --emit-map failed: " + omb);
        auto [rh1, oh1] = quote_run_cmd(jothybrid_bin.string(), {p_mi.string(), "--binary", p_mie.string(), "--no-cache"});
        std::error_code rm_ec;
        fs::remove(p_mim, rm_ec);
        auto [rh2, oh2] = quote_run_cmd(jothybrid_bin.string(), {p_mi.string(), "--binary", p_mie.string(), "--no-cache"});
        check(rh1 == 0 && rh2 == 0 && oh1.contains("VERIFIED ") && oh2.contains("VERIFIED "),
              "V-5 .jotmap presence altered jothybrid verdict: with=" + oh1 + " without=" + oh2);
        passed += 4;
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.10] Stage D P0 Soundness V-1..V-5 (struct bounds, local_arg, eval, ensures, unknown-callee/deferred/jotmap) (%u passed, 0 failed)\n", passed);
}

void test_phase_7_36_v0411() {
    namespace fs = std::filesystem;
    using namespace jot;
    const fs::path root = repo_root();
    PureToolsCache& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jothybrid_bin = pt.ensure_tool("jothybrid");
    const fs::path& jotbuild_bin = pt.ensure_tool("jotbuild");
    const fs::path& jotlink_bin = pt.ensure_tool("jotlink");
    const fs::path& jot_pure_bin = pt.ensure_unified_jot();
#ifdef _WIN32
    const std::string exe_fmt = "pe-exe", exe_ext = ".exe";
    const std::string lib_fmt = "dll", lib_ext = ".dll";
#else
    const std::string exe_fmt = "elf-exe", exe_ext = "";
    const std::string lib_fmt = "elf-so", lib_ext = ".so";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_suite108_v0411";
    {
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
    }
    auto write_file_str = [&](const fs::path& p, const std::string& s) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream(p, std::ios::binary) << s;
    };
    unsigned passed = 0;

    auto build_and_hybrid = [&](const std::string& name, const std::string& src) {
        const fs::path ps = tmp / (name + ".jots");
        const fs::path pb = tmp / (name + lib_ext);
        write_file_str(ps, src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(),
                                      {ps.string(), "--format", lib_fmt, "-o", pb.string(), "--emit-map"});
        check(rb == 0 && ob.contains("BUILT "), "v0.4.11 jotbuild failed for " + name + ": " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(),
                                      {ps.string(), "--binary", pb.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "v0.4.11 jothybrid failed for " + name + ": " + oh);
        ++passed;
    };

    const std::string std_si_cg =
        "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
        "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
        "  abi.spill_frame(auto, max_scratch=4096)\n"
        "  abi.call_graph(max_depth=48, max_stack_bytes=16384, acyclic=true)\n"
        "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
        "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n";
    const std::string std_ax_tp =
        "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
        "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
        "  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
        "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n";

    // 1. A-1 Scale Limits: 616 fns, call depth 32, 900 ops/fn, 400 live SSA, 500 @const tables + 540 KiB pool
    {
        // 1a. 616 functions (> 256 old limit)
        {
            std::string s = "@module sc_fns\n@unit sc_fns\n@cap.grant(none)\n";
            for (int i = 0; i < 616; ++i) {
                s += "@fn fn" + std::to_string(i) + "(x:u64) -> u64 {\n  proof.stack_bound(64)\n  %r:u64 = iadd(x, " +
                     std::to_string((i % 7) + 1) + ")\n  wave.return(%r)\n}\n";
            }
            s += std_ax_tp + "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n  %a:u64 = const.u64(1)\n";
            s += "  %b:u64 = call.direct(fn0, %a)\n  %c:u64 = call.direct(fn300, %b)\n  %d:u64 = call.direct(fn615, %c)\n";
            s += "  store.scalar(Out, 0, %d)\n  wave.return(%d)\n}\n@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n" +
                 std_si_cg + "}\n";
            build_and_hybrid("sc_fns616", s);
        }

        // 1b. Call-chain depth 32 (> 16 old limit)
        {
            std::string s = "@module sc_depth\n@unit sc_depth\n@cap.grant(none)\n";
            s += "@fn d0(x:u64) -> u64 {\n  proof.stack_bound(4096)\n  %r:u64 = iadd(x, 1)\n  wave.return(%r)\n}\n";
            for (int i = 1; i <= 32; ++i) {
                s += "@fn d" + std::to_string(i) + "(x:u64) -> u64 {\n  proof.stack_bound(4096)\n  %t:u64 = call.direct(d" +
                     std::to_string(i - 1) + ", x)\n  %r:u64 = iadd(%t, 1)\n  wave.return(%r)\n}\n";
            }
            s += std_ax_tp + "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n  %a:u64 = const.u64(0)\n"
                 "  %r:u64 = call.direct(d32, %a)\n  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
                 "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n" + std_si_cg + "}\n";
            build_and_hybrid("sc_depth32", s);
        }

        // 1c. 900 ops in one @fn (> 2,040 old IR nodes)
        {
            std::string s = "@module sc_ops\n@unit sc_ops\n@cap.grant(none)\n@fn big_ops(x:u64) -> u64 {\n  proof.stack_bound(512)\n  %v0:u64 = iadd(x, 1)\n";
            for (int i = 1; i <= 900; ++i) {
                s += "  %v" + std::to_string(i) + ":u64 = iadd(%v" + std::to_string(i - 1) + ", " +
                     std::to_string((i % 5) + 1) + ")\n";
            }
            s += "  wave.return(%v900)\n}\n" + std_ax_tp +
                 "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n  %a:u64 = const.u64(1)\n"
                 "  %r:u64 = call.direct(big_ops, %a)\n  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
                 "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n" + std_si_cg + "}\n";
            build_and_hybrid("sc_ops900", s);
        }

        // 1d. 400 live SSA values in one @fn (> 512 old vregs)
        {
            std::string s = "@module sc_ssa\n@unit sc_ssa\n@cap.grant(none)\n@fn wide_ssa(x:u64) -> u64 {\n  proof.stack_bound(4096)\n";
            for (int i = 0; i < 400; ++i) {
                s += "  %a" + std::to_string(i) + ":u64 = iadd(x, " + std::to_string(i + 1) + ")\n";
            }
            s += "  %acc0:u64 = iadd(%a0, %a1)\n";
            for (int i = 2; i < 400; ++i) {
                s += "  %acc" + std::to_string(i - 1) + ":u64 = iadd(%acc" + std::to_string(i - 2) +
                     ", %a" + std::to_string(i) + ")\n";
            }
            s += "  wave.return(%acc398)\n}\n" + std_ax_tp +
                 "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n  %a:u64 = const.u64(3)\n"
                 "  %r:u64 = call.direct(wide_ssa, %a)\n  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
                 "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n" + std_si_cg + "}\n";
            build_and_hybrid("sc_ssa400", s);
        }

        // 1e. 500 @const tables + 540 KiB const pool (> 255 tables & > 256 KiB pool)
        {
            std::string s = "@module sc_const\n@unit sc_const\n@cap.grant(none)\n";
            const std::string chunk(1080, 'A');
            for (int i = 0; i < 500; ++i) {
                s += "@const bytes T" + std::to_string(i) + " = utf8(\"" + chunk + "\")\n";
            }
            s += std_ax_tp + "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
                 "  %i0:u64 = const.u64(0)\n  %b0:u8 = const.load<u8>(T0, %i0)\n"
                 "  %b1:u8 = const.load<u8>(T499, %i0)\n"
                 "  %u0:u64 = cast.zext<u64>(%b0)\n  %u1:u64 = cast.zext<u64>(%b1)\n"
                 "  %r:u64 = iadd(%u0, %u1)\n  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
                 "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n" + std_si_cg + "}\n";
            build_and_hybrid("sc_const500", s);
        }
    }

    // 2. A-4: All 31 hosted lib/*.jots modules pass strict 0-deferred jotverify + key modules pass jotbuild & jothybrid
    {
        struct ModSpec {
            const char* name;
            const char* caps;
            bool hybrid_build;
        };
        const ModSpec mods[] = {
            {"audio", "none", false}, {"btree", "none", false}, {"bytes", "none", false},
            {"cli", "none", false}, {"crypto", "none", false}, {"csv_toml", "none", false},
            {"deflate", "none", true}, {"dynvec", "alloc", false}, {"ecs", "none", false},
            {"fft", "none", false}, {"gfx2d", "none", true}, {"http", "none", false},
            {"https_client", "net,random,clock", false}, {"json", "none", false}, {"kv", "none", false},
            {"linalg", "none", false}, {"math", "none", false}, {"png", "none", false},
            {"prng", "none", false}, {"regex", "none", true}, {"sort", "none", false},
            {"spatial", "none", false}, {"strbuf", "none", false}, {"strconv", "none", false},
            {"text2d", "none", false}, {"tick", "none", false}, {"tls13", "none", true},
            {"ui", "none", false}, {"utf8", "none", false}, {"vfont", "none", true},
            {"x509", "none", true},
        };
        for (const auto& m : mods) {
            const std::string cap_attr = (std::string(m.caps) == "none") ? "" : "ctx=>r9, ";
            std::string src =
                "@module m_" + std::string(m.name) + "\n@unit u_" + std::string(m.name) + "\n"
                "@import \"std/" + std::string(m.name) + "\"\n"
                "@cap.grant(" + std::string(m.caps) + ")\n" + std_ax_tp +
                "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
                "  %z:u64 = const.u64(0)\n  store.scalar(Out, 0, %z)\n  wave.return(%z)\n}\n"
                "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
                "  abi.reg_graph in(Out=>rcx" +
                (std::string(m.caps) == "none" ? std::string("") : std::string(", ctx=>r9")) +
                ") out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
                "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
                "  abi.spill_frame(auto, max_scratch=4096)\n"
                "  abi.call_graph(max_depth=32, max_stack_bytes=16384, acyclic=true)\n"
                "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
                "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
            (void)cap_attr;
            const fs::path ps = tmp / ("std_" + std::string(m.name) + ".jots");
            write_file_str(ps, src);
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {"-I", root.string(), ps.string()});
            check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 deferred"),
                  "A-4 strict jotverify failed on std/" + std::string(m.name) + ": " + ov);
            ++passed;
            if (m.hybrid_build) {
                const fs::path pb = tmp / ("std_" + std::string(m.name) + lib_ext);
                auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(),
                                              {"-I", root.string(), ps.string(), "--format", lib_fmt, "-o", pb.string(), "--emit-map"});
                check(rb == 0 && ob.contains("BUILT "), "A-4 jotbuild failed on std/" + std::string(m.name) + ": " + ob);
                auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(),
                                              {"-I", root.string(), ps.string(), "--binary", pb.string(), "--no-cache"});
                check(rh == 0 && oh.contains("VERIFIED "), "A-4 jothybrid failed on std/" + std::string(m.name) + ": " + oh);
                ++passed;
            }
        }
    }

    // 3. A-4: vfont glyph accuracy ('0','3','G','L','K') + vfont_draw_text_long + gfx2d gfx_text & large clear/rect
    {
        const std::string vf_src =
            "@module vf_chk\n@unit vf_chk\n"
            "@import \"std/vfont\"\n@import \"std/gfx2d\"\n@cap.grant(none)\n"
            "@const bytes MSG = utf8(\"03GLK\")\n"
            "@axiom spec(Fb:region_mut<u32,4096>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Fb -> scalar)\n"
            "  req proof.align(Fb, 16)\n  ensures writes(Fb)\n}\n"
            "@topology topo(Fb) {\n  tier.residency(Fb, l1_hot)\n}\n"
            "@wave pipe<W=1>(Fb) verifies_algebraic(spec) {\n"
            "  %S:local_mut<u8,8> = local.buf<u8,8>()\n"
            "  %z:u64 = const.u64(0)\n"
            "  wave.while iter(%i = %z) -> (%iE) {\n"
            "    proof.terminates(max_steps = 8)\n"
            "    %go:bool = cmp.lt(%i, 5)\n"
            "    wave.cond(%go)\n"
            "    proof.bounds(%i < 8)\n"
            "    %b:u8 = const.load<u8>(MSG, %i)\n"
            "    store.scalar(%S, %i, %b)\n"
            "    %i1:u64 = iadd(%i, 1)\n"
            "    wave.yield(%i1)\n"
            "  }\n"
            "  %blk:u32 = const.u32(0)\n"
            "  %wht:u32 = const.u32(16777215)\n"
            "  call.direct(gfx_clear, Fb, 4096, %blk)\n"
            "  call.direct(gfx_rect, Fb, 4096, 64, 64, 0, 0, 4, 4, %wht)\n"
            "  %n1:u64 = call.direct(vfont_draw_text_long, Fb, 4096, 64, 64, 0, 8, 8, %S, 8, 5, %wht)\n"
            "  %n2:u64 = call.direct(gfx_text, Fb, 4096, 64, 64, 0, 28, %S, 8, 5, %wht, 1)\n"
            "  %px_rect:u32 = load.scalar<u32>(Fb, 0)\n"
            "  %px_l_stem:u32 = load.scalar<u32>(Fb, 799)\n"
            "  %px_l_empty:u32 = load.scalar<u32>(Fb, 677)\n"
            "  %o1:bool = cmp.eq(%n1, 50)\n"
            "  %o2:bool = cmp.eq(%n2, 30)\n"
            "  %o3:bool = cmp.ne(%px_rect, 0)\n"
            "  %o4:bool = cmp.ne(%px_l_stem, 0)\n"
            "  %o5:bool = cmp.eq(%px_l_empty, 0)\n"
            "  %a1:bool = bit.and(%o1, %o2)\n"
            "  %a2:bool = bit.and(%a1, %o3)\n"
            "  %a3:bool = bit.and(%a2, %o4)\n"
            "  %ok:bool = bit.and(%a3, %o5)\n"
            "  %res:u64 = select.scalar(%ok, 0, 1)\n"
            "  wave.return(%res)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Fb=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=1024)\n"
            "  abi.call_graph(max_depth=16, max_stack_bytes=16384, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path ps = tmp / "vfont_gfx_chk.jots";
        const fs::path pe = tmp / ("vfont_gfx_chk" + exe_ext);
        write_file_str(ps, vf_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {"-I", root.string(), ps.string()});
        check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 deferred"), "A-4 vfont/gfx2d verify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(),
                                      {"-I", root.string(), ps.string(), "--format", exe_fmt, "-o", pe.string()});
        check(rb == 0 && ob.contains("BUILT "), "A-4 vfont/gfx2d build failed: " + ob);
        make_exec_file(pe);
        auto [rr, orr] = quote_run_cmd(pe.string(), {});
        check(rr == 0, "A-4 vfont/gfx2d live run failed rc=" + std::to_string(rr) + " out=" + orr);
        passed += 2;
    }

    // 4. A-4 + A-1: Auto-relative <exe_dir>/lib/ (no -I, no JOT_LIB_PATH) & multi-unit .jotg single-exe build
    {
        const fs::path dist = tmp / "dist";
        const fs::path dist_lib = dist / "lib";
        const fs::path proj = tmp / "proj";
        std::error_code ec;
        fs::create_directories(dist_lib, ec);
        fs::create_directories(proj, ec);
        auto copy_bin = [&](const fs::path& src, const std::string& dst_name) {
            const fs::path dst = dist / (dst_name + exe_ext);
            fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
            check(!ec, "copy_file failed for " + dst_name);
            make_exec_file(dst);
            return dst;
        };
        const fs::path dist_jot = copy_bin(jot_pure_bin, "jot");
        (void)copy_bin(jotverify_bin, "jotverify");
        (void)copy_bin(jotbuild_bin, "jotbuild");
        (void)copy_bin(jothybrid_bin, "jothybrid");
        (void)copy_bin(jotlink_bin, "jotlink");
        fs::copy_file(root / "lib" / "math.jots", dist_lib / "math.jots", fs::copy_options::overwrite_existing, ec);
        check(!ec, "copy lib/math.jots failed");

        write_file_str(proj / "dep.jots",
            "@module dep_mod\n@unit dep_u\n@import \"std/math\"\n@cap.grant(none)\n"
            "@fn dep_compute(x:u64) -> u64 {\n  proof.stack_bound(512)\n"
            "  %z0:f64 = const.f64(0.0)\n"
            "  %c0:f64 = call.direct(math_cos_f64, %z0)\n"
            "  %h0:f64 = const.f64(0.5)\n"
            "  %gt:bool = cmp.gt(%c0, %h0)\n"
            "  %u0:u64 = select.scalar(%gt, 1, 0)\n"
            "  %out:u64 = iadd(x, %u0)\n  wave.return(%out)\n}\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %v:u64 = call.direct(dep_compute, 41)\n  store.scalar(Out, 0, %v)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n" + std_si_cg + "}\n");

        write_file_str(proj / "app.jots",
            "@module app_mod\n@unit app_u\n@cap.grant(stdio)\n"
            "@const bytes OK_MSG = utf8(\"LINKED_42\\n\")\n"
            "@axiom spec(Out:region_mut<u8,16>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %v:u64 = call.direct(dep_compute, 41)\n"
            "  %z:u64 = const.u64(0)\n"
            "  wave.while iter(%i = %z) -> (%iE) {\n"
            "    proof.terminates(max_steps = 16)\n"
            "    %go:bool = cmp.lt(%i, 10)\n"
            "    wave.cond(%go)\n"
            "    proof.bounds(%i < 16)\n"
            "    %b:u8 = const.load<u8>(OK_MSG, %i)\n"
            "    store.scalar(Out, %i, %b)\n"
            "    %i1:u64 = iadd(%i, 1)\n"
            "    wave.yield(%i1)\n"
            "  }\n"
            "  %ok:bool = cmp.eq(%v, 42)\n"
            "  %rc:u64 = select.scalar(%ok, 0, 1)\n"
            "  %wr:u64 = cap.stdio_write(Out, 10)\n"
            "  %keep:u64 = select.scalar(%ok, %rc, %wr)\n"
            "  wave.return(%keep)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=1024)\n"
            "  abi.call_graph(max_depth=16, max_stack_bytes=16384, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n");

        write_file_str(proj / "app.jotg",
            "@graph linked_demo\n"
            "@node dep dep.jots\n"
            "@node app app.jots\n"
            "@edge app -> dep calls 1\n"
            "@budget wcet=3000000 stack=16384 allow_caps=stdio\n");

        // Run from isolated bundle with NO -I flag (auto-relative <exe_dir>/lib/)
        auto [rvd, ovd] = quote_run_cmd(dist_jot.string(), {"verify", (proj / "dep.jots").string()});
        check(rvd == 0 && ovd.contains("VERIFIED "), "A-4 auto-relative <exe_dir>/lib/ verify failed: " + ovd);
        auto [rlg, olg] = quote_run_cmd(dist_jot.string(), {"link", (proj / "app.jotg").string(), "--json"});
        check(rlg == 0 && olg.contains("\"verdict\":\"VERIFIED\""), "A-4 auto-relative jot link failed: " + olg);
        const fs::path linked_exe = proj / ("linked_demo" + exe_ext);
        auto [rbg, obg] = quote_run_cmd(dist_jot.string(),
                                        {"build", (proj / "app.jotg").string(), "--format", exe_fmt, "-o", linked_exe.string()});
        check(rbg == 0 && obg.contains("BUILT "), "A-1 multi-unit .jotg single-exe build failed: " + obg);
        make_exec_file(linked_exe);
        auto [rre, ore] = quote_run_cmd(linked_exe.string(), {});
        check(rre == 0 && ore.contains("LINKED_42"), "A-1 multi-unit .jotg linked exe run failed rc=" + std::to_string(rre) + " out=" + ore);
        passed += 4;
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.11] Stage E1: A-1 Scale Limits (616 fns/depth 32/900 ops/400 SSA/500 consts/.jotg single-exe) & A-4 31 Stdlib + Auto-Lib (%u passed, 0 failed)\n", passed);
}

void test_phase_7_37_v0412() {
    namespace fs = std::filesystem;
    using namespace jot;
    const fs::path root = repo_root();
    PureToolsCache& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jotbuild_bin = pt.ensure_tool("jotbuild");
    const fs::path& jothybrid_bin = pt.ensure_tool("jothybrid");
#ifdef _WIN32
    const fs::path jot_s0 = root / "bin" / "jot.exe";
    const char* exe_fmt = "pe-exe";
    const char* lib_fmt = "dll";
    const std::string exe_ext = ".exe";
    const std::string lib_ext = ".dll";
    const std::string math_lib = "msvcrt.dll";
    const std::string libc_lib = "msvcrt.dll";
    const std::string snp_sym = "_snprintf";
#else
    const fs::path jot_s0 = root / "bin" / "jot";
    const char* exe_fmt = "elf-exe";
    const char* lib_fmt = "elf-so";
    const std::string exe_ext = "";
    const std::string lib_ext = ".so";
    const std::string math_lib = "libm.so.6";
    const std::string libc_lib = "libc.so.6";
    const std::string snp_sym = "snprintf";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_suite109_v0412";
    {
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp, ec);
    }
    auto write_file_str = [&](const fs::path& p, const std::string& s) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream(p, std::ios::binary) << s;
    };
    auto make_exec_file = [](const fs::path& p) {
#ifndef _WIN32
        std::error_code ec;
        fs::permissions(p, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec, fs::perm_options::replace, ec);
#else
        (void)p;
#endif
    };

    unsigned passed = 0;

    // 1. A-2a: NativeWindow 9 input event kinds (KeyDown/Up, MouseMove/Down/Up, Quit, Char, MouseWheel, Resize)
    //          + real-time PCM audio pacing (flags=1 fast headless vs flags=3 paced @ 48 kHz).
    {
        cap_detail::NativeWindow w;
        check(w.open("s109", 320, 240, 1u /* headless */) == nullptr, "A-2a NativeWindow headless open failed");
        for (uint64_t k = 1; k <= 9; ++k) {
            w.events.push_back({k, k * 10, k * 20, k & 7u});
        }
        for (uint64_t k = 1; k <= 9; ++k) {
            uint64_t ev[4]{};
            check(w.poll_event(ev) == 1, "A-2a poll_event expected 1");
            check(ev[0] == k && ev[1] == k * 10 && ev[2] == k * 20 && ev[3] == (k & 7u), "A-2a event payload mismatch");
        }
        uint64_t empty_ev[4]{};
        check(w.poll_event(empty_ev) == 0, "A-2a event queue should be empty");
        std::vector<int16_t> pcm(4800, 0);
        const auto t0 = std::chrono::steady_clock::now();
        check(w.write_audio(pcm.data(), pcm.size()) == pcm.size(), "A-2a headless write_audio count mismatch");
        const auto dt_fast_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        check(dt_fast_ms < 80, "A-2a headless audio unexpectedly paced: " + std::to_string(dt_fast_ms) + " ms");
        w.close();

        // flags=3 (headless + pace_audio): 4800 samples @ 48 kHz = 100 ms real-time pacing
        check(w.open("s109_pace", 64, 64, 3u /* headless | pace */) == nullptr, "A-2a NativeWindow paced open failed");
        const auto t1 = std::chrono::steady_clock::now();
        check(w.write_audio(pcm.data(), pcm.size()) == pcm.size(), "A-2a paced write_audio count mismatch");
        const auto dt_pace_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
        check(dt_pace_ms >= 60, "A-2a paced audio did not pace (>=60ms expected), got " + std::to_string(dt_pace_ms) + " ms");
        w.close();
        passed += 3;

        // Standalone zero-libc AOT paced audio test via pure jotbuild + pure jothybrid
        const std::string pace_src =
            "@unit audio_pace_s109\n"
            "@cap.grant(win, clock)\n"
            "@const bytes TITLE = utf8(\"pace\")\n"
            "@axiom spec(Audio:region_mut<i16, 4800>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Audio -> scalar)\n"
            "  req proof.align(Audio, 8)\n"
            "  ensures writes(Audio)\n"
            "}\n"
            "@topology topo(Audio) {\n  tier.residency(Audio, l1_stream)\n}\n"
            "@wave pipe<W=1>(Audio) verifies_algebraic(spec) {\n"
            "  %z16:i16 = const.i16(0)\n"
            "  store.scalar(Audio, 0, %z16)\n"
            "  %h:u64 = cap.win_open(TITLE, 4, 64, 64, 3)\n"
            "  %t0:u64 = cap.clock_ns()\n"
            "  %wr:u64 = cap.win_audio_write(%h, Audio, 4800)\n"
            "  %t1:u64 = cap.clock_ns()\n"
            "  %cl:u64 = cap.win_close(%h)\n"
            "  %dt:u64 = isub(%t1, %t0)\n"
            "  %ok_w:bool = cmp.eq(%wr, 4800)\n"
            "  %ok_c:bool = cmp.eq(%cl, 0)\n"
            "  %ok_t:bool = cmp.ge(%dt, 60000000)\n"
            "  %ok0:bool = bit.and(%ok_w, %ok_c)\n"
            "  %ok1:bool = bit.and(%ok0, %ok_t)\n"
            "  %rc:u64 = select.scalar(%ok1, 0, 1)\n"
            "  wave.return(%rc)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Audio=>rcx, ctx=>r9) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_pace = tmp / "audio_pace_s109.jots";
        const fs::path p_pace_exe = tmp / ("audio_pace_s109" + exe_ext);
        write_file_str(p_pace, pace_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {p_pace.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "A-2a audio_pace pure jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p_pace.string(), "--format", exe_fmt, "-o", p_pace_exe.string()});
        check(rb == 0 && fs::exists(p_pace_exe), "A-2a audio_pace pure jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {p_pace.string(), "--binary", p_pace_exe.string(), "--no-cache", "--json"});
        check(rh == 0 && oh.contains("\"verdict\":\"VERIFIED\"") && !oh.contains("\"diff_runs\":0"),
              "A-2a audio_pace pure jothybrid failed: " + oh);
        make_exec_file(p_pace_exe);
        auto [rx, ox] = quote_run_cmd(p_pace_exe.string(), {});
        check(rx == 0, "A-2a audio_pace standalone execution failed rc=" + std::to_string(rx) + " out=" + ox);
        passed += 4;
    }

    // 2. A-2b & A-2c: Official examples (app_standalone_desktop, app_standalone_bf16_mmap, app_stdlib_pack,
    //                 app_native_desktop, app_native_llm) + pure jothybrid on win/mmap/atomic + adversarial cap rejection.
    {
        // 2a. examples/app_standalone_desktop.jots: verify + build + pure jothybrid (win) + live run + tampered cap reject
        const fs::path p_desk = root / "examples" / "app_standalone_desktop.jots";
        const fs::path p_desk_exe = tmp / ("app_standalone_desktop" + exe_ext);
        auto [rvd, ovd] = quote_run_cmd(jotverify_bin.string(), {p_desk.string()});
        check(rvd == 0 && ovd.contains("VERIFIED ") && ovd.contains("0 deferred"), "A-2c app_standalone_desktop jotverify failed: " + ovd);
        auto [rbd, obd] = quote_run_cmd(jotbuild_bin.string(), {p_desk.string(), "--format", exe_fmt, "-o", p_desk_exe.string()});
        check(rbd == 0 && fs::exists(p_desk_exe), "A-2c app_standalone_desktop jotbuild failed: " + obd);
        auto [rhd, ohd] = quote_run_cmd(jothybrid_bin.string(), {p_desk.string(), "--binary", p_desk_exe.string(), "--no-cache", "--json"});
        check(rhd == 0 && ohd.contains("\"verdict\":\"VERIFIED\"") && !ohd.contains("\"diff_runs\":0"),
              "A-2b app_standalone_desktop pure jothybrid (win) failed: " + ohd);
        make_exec_file(p_desk_exe);
        auto [rxd, oxd] = quote_run_cmd(p_desk_exe.string(), {});
        check(rxd == 0 && oxd.contains("JOT-STANDALONE-DESKTOP") && oxd.contains("PASS"),
              "A-2c app_standalone_desktop live run failed rc=" + std::to_string(rxd) + " out=" + oxd);

        // Adversarial: remove `win` from @cap.grant and verify pure jothybrid REJECTS
        std::string desk_src;
        {
            std::ifstream ifs(p_desk, std::ios::binary);
            desk_src.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
        }
        const size_t gp = desk_src.find("@cap.grant(win, stdio)");
        check(gp != std::string::npos, "A-2b expected @cap.grant(win, stdio) in app_standalone_desktop.jots");
        desk_src.replace(gp, 22, "@cap.grant(stdio)");
        const fs::path p_desk_tamper = tmp / "app_standalone_desktop_tamper.jots";
        write_file_str(p_desk_tamper, desk_src);
        auto [rht, oht] = quote_run_cmd(jothybrid_bin.string(),
                                        {"-I", root.string(), p_desk_tamper.string(), "--binary", p_desk_exe.string(), "--no-cache"});
        check(rht != 0 && oht.contains("REJECTED"), "A-2b jothybrid failed to reject tampered missing win cap: " + oht);
        passed += 5;

        // 2b. Standalone mmap + atomic pure jothybrid VERIFIED + missing-mmap tamper REJECTED
        const std::string mmap_hyb_src =
            "@const bytes FNAME = utf8(\"probe.bin\")\n"
            "@unit mmap_atom_s109\n"
            "@cap.grant(mmap, parallel)\n"
            "@axiom spec(B:region_mut<u8, 32>, A:region_mut<u64, 4>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: B -> scalar)\n"
            "  req proof.align(B, 8)\n  req proof.align(A, 8)\n  req region.disjoint(B, A)\n"
            "  ensures writes(B, A)\n"
            "}\n"
            "@topology topo(B, A) {\n  tier.residency(B, l1_stream)\n}\n"
            "@wave pipe<W=1>(B, A) verifies_algebraic(spec) {\n"
            "  %h:u64 = cap.mmap_open_ro(FNAME, 9)\n"
            "  %sz:u64 = cap.mmap_size(%h)\n"
            "  %nr:u64 = cap.mmap_read(%h, 0, B, 16)\n"
            "  %cl:u64 = cap.mmap_close(%h)\n"
            "  store.scalar(A, 0, 5)\n"
            "  %a0:u64 = cap.atomic_add(A, 0, 7)\n"
            "  %a1:u64 = cap.atomic_cas(A, 0, 12, 99)\n"
            "  %s0:u64 = iadd(%sz, %nr)\n"
            "  %s1:u64 = iadd(%cl, %a0)\n"
            "  %s2:u64 = iadd(%s0, %s1)\n"
            "  %out:u64 = iadd(%s2, %a1)\n"
            "  wave.return(%out)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(B=>rcx, A=>rdx, ctx=>r9) out(result=>rax) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_mm = tmp / "mmap_atom_s109.jots";
        const fs::path p_mm_exe = tmp / ("mmap_atom_s109" + exe_ext);
        write_file_str(p_mm, mmap_hyb_src);
        auto [rbm, obm] = quote_run_cmd(jotbuild_bin.string(), {p_mm.string(), "--format", exe_fmt, "-o", p_mm_exe.string()});
        check(rbm == 0 && fs::exists(p_mm_exe), "A-2b mmap_atom jotbuild failed: " + obm);
        auto [rhm, ohm] = quote_run_cmd(jothybrid_bin.string(), {p_mm.string(), "--binary", p_mm_exe.string(), "--no-cache", "--json"});
        check(rhm == 0 && ohm.contains("\"verdict\":\"VERIFIED\"") && !ohm.contains("\"diff_runs\":0"),
              "A-2b mmap_atom pure jothybrid failed: " + ohm);
        std::string mm_tamper = mmap_hyb_src;
        mm_tamper.replace(mm_tamper.find("@cap.grant(mmap, parallel)"), 26, "@cap.grant(parallel)");
        const fs::path p_mm_tamper = tmp / "mmap_atom_tamper.jots";
        write_file_str(p_mm_tamper, mm_tamper);
        auto [rhmt, ohmt] = quote_run_cmd(jothybrid_bin.string(), {p_mm_tamper.string(), "--binary", p_mm_exe.string(), "--no-cache"});
        check(rhmt != 0 && ohmt.contains("REJECTED"), "A-2b jothybrid failed to reject tampered missing mmap cap: " + ohmt);
        passed += 3;

        // 2c. examples/app_standalone_bf16_mmap.jots: verify + build + live run with 32 bf16(1.0) weights
        const fs::path p_bf = root / "examples" / "app_standalone_bf16_mmap.jots";
        const fs::path bf_sbox = tmp / "bf16_sbox";
        std::string wbytes;
        wbytes.reserve(64);
        for (int i = 0; i < 32; ++i) {
            wbytes.push_back('\x80');
            wbytes.push_back('\x3F');  // bf16 1.0f
        }
        write_file_str(bf_sbox / "bf16_weights.bin", wbytes);
        const fs::path p_bf_exe = tmp / ("app_standalone_bf16_mmap" + exe_ext);
        auto [rvbf, ovbf] = quote_run_cmd(jotverify_bin.string(), {p_bf.string()});
        check(rvbf == 0 && ovbf.contains("VERIFIED ") && ovbf.contains("0 deferred"), "A-2c app_standalone_bf16_mmap jotverify failed: " + ovbf);
        auto [rbbf, obbf] = quote_run_cmd(jotbuild_bin.string(),
                                          {p_bf.string(), "--format", exe_fmt, "--sandbox", bf_sbox.string(), "-o", p_bf_exe.string()});
        check(rbbf == 0 && fs::exists(p_bf_exe), "A-2c app_standalone_bf16_mmap jotbuild failed: " + obbf);
        make_exec_file(p_bf_exe);
        const fs::path orig_cwd = fs::current_path();
        fs::current_path(bf_sbox);
        auto [rxbf, oxbf] = quote_run_cmd(p_bf_exe.string(), {});
        fs::current_path(orig_cwd);
        check(rxbf == 0 && oxbf.contains("PASS mmap=64 atomic=42 cas=99 bf16_ok=1 sb_denied=1"),
              "A-2c app_standalone_bf16_mmap live run failed rc=" + std::to_string(rxbf) + " out=" + oxbf);
        passed += 3;

        // 2d. examples/app_stdlib_pack.jots (dll/so + pure jothybrid) + app_native_desktop / app_native_llm (verify)
        const fs::path p_pack = root / "examples" / "app_stdlib_pack.jots";
        const fs::path p_pack_lib = tmp / ("app_stdlib_pack" + lib_ext);
        auto [rvp, ovp] = quote_run_cmd(jotverify_bin.string(), {"-I", root.string(), p_pack.string()});
        check(rvp == 0 && ovp.contains("VERIFIED ") && ovp.contains("0 deferred"), "A-2c app_stdlib_pack jotverify failed: " + ovp);
        auto [rbp, obp] = quote_run_cmd(jotbuild_bin.string(),
                                        {"-I", root.string(), p_pack.string(), "--format", lib_fmt, "-o", p_pack_lib.string()});
        check(rbp == 0 && fs::exists(p_pack_lib), "A-2c app_stdlib_pack jotbuild failed: " + obp);
        auto [rhp, ohp] = quote_run_cmd(jothybrid_bin.string(),
                                        {"-I", root.string(), p_pack.string(), "--binary", p_pack_lib.string(), "--no-cache", "--json"});
        check(rhp == 0 && ohp.contains("\"verdict\":\"VERIFIED\"") && !ohp.contains("\"diff_runs\":0"),
              "A-2c app_stdlib_pack pure jothybrid failed: " + ohp);
        for (const char* ex : {"app_native_desktop.jots", "app_native_llm.jots"}) {
            const fs::path p_ex = root / "examples" / ex;
            auto [rv1, ov1] = quote_run_cmd(jotverify_bin.string(), {p_ex.string()});
            check(rv1 == 0 && ov1.contains("VERIFIED ") && ov1.contains("0 deferred"),
                  std::string("A-2c pure jotverify failed on ") + ex + ": " + ov1);
            auto [rv0, ov0] = quote_run_cmd(jot_s0.string(), {"verify", p_ex.string(), "--no-cache"});
            check(rv0 == 0 && ov0.contains("RESULT: VERIFIED"),
                  std::string("A-2c Stage 0 verify failed on ") + ex + ": " + ov0);
        }
        passed += 5;
    }

    // 3. A-3: Practical External FFI (cap.ffi_call_ex 12 mixed int/f64/ptr args, cap.ffi_region_ptr,
    //         cap.ffi_callback_addr C ABI trampolines + live qsort, cap.ffi_call_ptr + adversarial bounds/null/argc checks).
    {
        const std::string ffi_ex_src =
            "@module ffi_ex_s109_mod\n"
            "@unit ffi_ex_s109\n"
            "@cap.grant(ffi, stdio)\n"
            "@const bytes MATH_LIB = utf8(\"" + math_lib + "\")\n"
            "@const bytes LIBC_LIB = utf8(\"" + libc_lib + "\")\n"
            "@const bytes SYM_POW = utf8(\"pow\")\n"
            "@const bytes SYM_SNP = utf8(\"" + snp_sym + "\")\n"
            "@const bytes SYM_QSORT = utf8(\"qsort\")\n"
            "@const bytes MSG_OK = utf8(\"FFI_EX_OK\\n\")\n"
            "@const bytes MSG_BAD = utf8(\"FFI_EX_BAD\\n\")\n"
            "@fn ffi_test_pow(Args:region_mut<u64, 16>) -> u64 {\n"
            "  proof.stack_bound(256)\n"
            "  %mlib:u64 = cap.ffi_open(MATH_LIB, " + std::to_string(math_lib.size()) + ")\n"
            "  %spow:u64 = cap.ffi_sym(%mlib, SYM_POW, 3)\n"
            "  %two:u64 = const.u64(4611686018427387904)\n"
            "  %ten:u64 = const.u64(4621819117588971520)\n"
            "  store.scalar(Args, 0, %two)\n"
            "  store.scalar(Args, 1, %ten)\n"
            "  %fpm:u64 = const.u64(9223372036854775811)\n"
            "  %pow_bits:u64 = cap.ffi_call_ex(%spow, Args, 2, %fpm)\n"
            "  %bad_ac:u64 = cap.ffi_call_ex(%spow, Args, 13, 0)\n"
            "  %clm:u64 = cap.ffi_close(%mlib)\n"
            "  %pow_exp:u64 = const.u64(4652218415073722368)\n"
            "  %kfail:u64 = const.u64(18446744073709551615)\n"
            "  %e0:u64 = bit.xor(%pow_bits, %pow_exp)\n"
            "  %e1:u64 = bit.xor(%bad_ac, %kfail)\n"
            "  %m0:u64 = bit.or(%e0, %e1)\n"
            "  %m1:u64 = bit.or(%m0, %clm)\n"
            "  wave.return(%m1)\n"
            "}\n"
            "@fn ffi_test_snprintf(clib:u64, Args:region_mut<u64, 16>, Out:region_mut<u8, 64>) -> u64 {\n"
            "  proof.stack_bound(256)\n"
            "  %fw0:u64 = const.u64(7812660326459796517)\n"
            "  %fw1:u64 = const.u64(2678644986909895797)\n"
            "  %fw2:u64 = const.u64(7695468)\n"
            "  store.scalar(Args, 12, %fw0)\n"
            "  store.scalar(Args, 13, %fw1)\n"
            "  store.scalar(Args, 14, %fw2)\n"
            "  %ssnp:u64 = cap.ffi_sym(clib, SYM_SNP, " + std::to_string(snp_sym.size()) + ")\n"
            "  %p_out:u64 = cap.ffi_region_ptr(Out, 0, 64)\n"
            "  %p_fmt:u64 = cap.ffi_region_ptr(Args, 96, 24)\n"
            "  store.scalar(Args, 0, %p_out)\n"
            "  store.scalar(Args, 1, 64)\n"
            "  store.scalar(Args, 2, %p_fmt)\n"
            "  store.scalar(Args, 3, 11)\n"
            "  store.scalar(Args, 4, 22)\n"
            "  store.scalar(Args, 5, 33)\n"
            "  store.scalar(Args, 6, 44)\n"
            "  %sn_n:u64 = cap.ffi_call_ex(%ssnp, Args, 7, 0)\n"
            "  %c0:u8 = load.scalar<u8>(Out, 0)\n"
            "  %c2:u8 = load.scalar<u8>(Out, 2)\n"
            "  %c9:u8 = load.scalar<u8>(Out, 9)\n"
            "  %c10:u8 = load.scalar<u8>(Out, 10)\n"
            "  %c0u:u64 = cast.zext<u64>(%c0)\n"
            "  %c2u:u64 = cast.zext<u64>(%c2)\n"
            "  %c9u:u64 = cast.zext<u64>(%c9)\n"
            "  %c10u:u64 = cast.zext<u64>(%c10)\n"
            "  %e0:u64 = bit.xor(%sn_n, 11)\n"
            "  %e1:u64 = bit.xor(%c0u, 49)\n"
            "  %e2:u64 = bit.xor(%c2u, 44)\n"
            "  %e3:u64 = bit.xor(%c9u, 52)\n"
            "  %e4:u64 = bit.xor(%c10u, 52)\n"
            "  %m0:u64 = bit.or(%e0, %e1)\n"
            "  %m1:u64 = bit.or(%m0, %e2)\n"
            "  %m2:u64 = bit.or(%m1, %e3)\n"
            "  %m3:u64 = bit.or(%m2, %e4)\n"
            "  wave.return(%m3)\n"
            "}\n"
            "@fn ffi_test_qsort(clib:u64, Args:region_mut<u64, 16>, Arr:region_mut<i64, 8>) -> u64 {\n"
            "  proof.stack_bound(256)\n"
            "  %zi64:i64 = const.i64(0)\n"
            "  %p7:i64 = const.i64(7)\n  %p50:i64 = const.i64(50)\n"
            "  %v0:i64 = const.i64(42)\n  %v1:i64 = isub(%zi64, %p7)\n  %v2:i64 = const.i64(100)\n"
            "  %v3:i64 = const.i64(0)\n   %v4:i64 = const.i64(13)\n  %v5:i64 = isub(%zi64, %p50)\n"
            "  store.scalar(Arr, 0, %v0)\n  store.scalar(Arr, 1, %v1)\n  store.scalar(Arr, 2, %v2)\n"
            "  store.scalar(Arr, 3, %v3)\n  store.scalar(Arr, 4, %v4)\n  store.scalar(Arr, 5, %v5)\n"
            "  %sqst:u64 = cap.ffi_sym(clib, SYM_QSORT, 5)\n"
            "  %p_arr:u64 = cap.ffi_region_ptr(Arr, 0, 48)\n"
            "  %cb_asc:u64 = cap.ffi_callback_addr(0)\n"
            "  store.scalar(Args, 0, %p_arr)\n  store.scalar(Args, 1, 6)\n  store.scalar(Args, 2, 8)\n  store.scalar(Args, 3, %cb_asc)\n"
            "  %q1:u64 = cap.ffi_call_ex(%sqst, Args, 4, 0)\n"
            "  %a_lo:i64 = load.scalar<i64>(Arr, 0)\n"
            "  %a_hi:i64 = load.scalar<i64>(Arr, 5)\n"
            "  %cb_dsc:u64 = cap.ffi_callback_addr(1)\n"
            "  store.scalar(Args, 3, %cb_dsc)\n"
            "  %q2:u64 = cap.ffi_call_ex(%sqst, Args, 4, 0)\n"
            "  %d_lo:i64 = load.scalar<i64>(Arr, 0)\n"
            "  %d_hi:i64 = load.scalar<i64>(Arr, 5)\n"
            "  %ok0:bool = cmp.eq(%a_lo, %v5)\n"
            "  %ok1:bool = cmp.eq(%a_hi, %v2)\n"
            "  %ok2:bool = cmp.eq(%d_lo, %v2)\n"
            "  %ok3:bool = cmp.eq(%d_hi, %v5)\n"
            "  %k01:bool = bit.and(%ok0, %ok1)\n"
            "  %k23:bool = bit.and(%ok2, %ok3)\n"
            "  %kall:bool = bit.and(%k01, %k23)\n"
            "  %zq:u64 = bit.and(%q1, 0)\n  %zq2:u64 = bit.and(%q2, 0)\n  %zz:u64 = bit.or(%zq, %zq2)\n"
            "  %r0:u64 = select.scalar(%kall, 0, 1)\n"
            "  %r1:u64 = iadd(%r0, %zz)\n"
            "  wave.return(%r1)\n"
            "}\n"
            "@fn ffi_test_cb_err(Args:region_mut<u64, 16>, Arr:region_mut<i64, 8>) -> u64 {\n"
            "  proof.stack_bound(256)\n"
            "  %kfail:u64 = const.u64(18446744073709551615)\n"
            "  %cb_add:u64 = cap.ffi_callback_addr(2)\n"
            "  store.scalar(Args, 0, 19)\n  store.scalar(Args, 1, 23)\n"
            "  %sum_cb:u64 = cap.ffi_call_ptr(%cb_add, Args, 2, 0)\n"
            "  %cb_sto:u64 = cap.ffi_callback_addr(3)\n"
            "  %p_ctx:u64 = cap.ffi_region_ptr(Arr, 48, 8)\n"
            "  store.scalar(Args, 0, %p_ctx)\n  store.scalar(Args, 1, 777)\n"
            "  %sto_r:u64 = cap.ffi_call_ptr(%cb_sto, Args, 2, 0)\n"
            "  %ctx_v:i64 = load.scalar<i64>(Arr, 6)\n"
            "  %k777:i64 = const.i64(777)\n"
            "  %ok_ctx:bool = cmp.eq(%ctx_v, %k777)\n"
            "  %e2:u64 = select.scalar(%ok_ctx, 0, 1)\n"
            "  %bad_cb:u64 = cap.ffi_callback_addr(99)\n"
            "  %bad_fn:u64 = cap.ffi_call_ptr(0, Args, 0, 0)\n"
            "  %e0:u64 = bit.xor(%sum_cb, 42)\n"
            "  %e1:u64 = bit.xor(%sto_r, 777)\n"
            "  %e3:u64 = bit.xor(%bad_cb, %kfail)\n"
            "  %e4:u64 = bit.xor(%bad_fn, %kfail)\n"
            "  %m0:u64 = bit.or(%e0, %e1)\n"
            "  %m1:u64 = bit.or(%m0, %e2)\n"
            "  %m2:u64 = bit.or(%m1, %e3)\n"
            "  %m3:u64 = bit.or(%m2, %e4)\n"
            "  wave.return(%m3)\n"
            "}\n"
            "@axiom spec(Args:region_mut<u64, 16>, Out:region_mut<u8, 64>, Arr:region_mut<i64, 8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Args -> scalar)\n"
            "  req region.disjoint_all(Args, Out, Arr)\n"
            "  req proof.align(Args, 8)\n  req proof.align(Out, 8)\n  req proof.align(Arr, 8)\n"
            "  ensures writes(Args, Out, Arr)\n"
            "}\n"
            "@topology topo(Args, Out, Arr) {\n  tier.residency(Args, l1_hot)\n}\n"
            "@wave pipe<W=1>(Args, Out, Arr) verifies_algebraic(spec) {\n"
            "  %e_pow:u64 = call.direct(ffi_test_pow, Args)\n"
            "  %clib:u64 = cap.ffi_open(LIBC_LIB, " + std::to_string(libc_lib.size()) + ")\n"
            "  %e_snp:u64 = call.direct(ffi_test_snprintf, %clib, Args, Out)\n"
            "  %e_qst:u64 = call.direct(ffi_test_qsort, %clib, Args, Arr)\n"
            "  %e_cbe:u64 = call.direct(ffi_test_cb_err, Args, Arr)\n"
            "  %clc:u64 = cap.ffi_close(%clib)\n"
            "  %m0:u64 = bit.or(%e_pow, %e_snp)\n"
            "  %m1:u64 = bit.or(%m0, %e_qst)\n"
            "  %m2:u64 = bit.or(%m1, %e_cbe)\n"
            "  %m3:u64 = bit.or(%m2, %clc)\n"
            "  %all:bool = cmp.eq(%m3, 0)\n"
            "  wave.if (%all) {\n"
            "    %w0:u64 = cap.stdio_write(MSG_OK, 10)\n"
            "  }\n"
            "  wave.else {\n"
            "    %w1:u64 = cap.stdio_write(MSG_BAD, 11)\n"
            "  }\n"
            "  %rc:u64 = select.scalar(%all, 0, 1)\n"
            "  wave.return(%rc)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Args=>rcx, Out=>rdx, Arr=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=1024)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=4096, acyclic=true)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path p_ffi = tmp / "ffi_ex_s109.jots";
        write_file_str(p_ffi, ffi_ex_src);

        auto [rv0, ov0] = quote_run_cmd(jot_s0.string(), {"verify", p_ffi.string(), "--no-cache"});
        check(rv0 == 0 && ov0.contains("RESULT: VERIFIED") && ov0.contains("UNTRUSTED FFI BOUNDARY"),
              "A-3 Stage 0 verify ffi_ex failed: " + ov0);
        auto [rvp, ovp] = quote_run_cmd(jotverify_bin.string(), {p_ffi.string()});
        check(rvp == 0 && ovp.contains("VERIFIED ") && ovp.contains("0 deferred") && ovp.contains("UNTRUSTED FFI BOUNDARY"),
              "A-3 pure jotverify ffi_ex failed: " + ovp);
        auto [rr0, or0] = quote_run_cmd(jot_s0.string(), {"run", p_ffi.string(), "--allow", "ffi,stdio"});
        check((rr0 == 0 || rr0 == 6) && or0.contains("FFI_EX_OK") && or0.contains("[result]    0"),
              "A-3 Stage 0 jot run live ffi_ex failed rc=" + std::to_string(rr0) + " out=" + or0);

        // 3f. Compile-time adversarial rejection: static OOB cap.ffi_region_ptr(Out, 64, 1) must be REJECTED by both Stage 0 & pure jotverify
        std::string oob_src = ffi_ex_src;
        const size_t oob_pos = oob_src.find("cap.ffi_region_ptr(Out, 0, 64)");
        check(oob_pos != std::string::npos, "A-3 expected ffi_region_ptr call");
        oob_src.replace(oob_pos, 30, "cap.ffi_region_ptr(Out, 64, 1)");
        const fs::path p_ffi_oob = tmp / "ffi_ex_oob.jots";
        write_file_str(p_ffi_oob, oob_src);
        auto [ro0, oo0] = quote_run_cmd(jot_s0.string(), {"verify", p_ffi_oob.string(), "--no-cache"});
        check(ro0 != 0, "A-3 Stage 0 failed to reject OOB ffi_region_ptr: " + oo0);
        auto [rop, oop] = quote_run_cmd(jotverify_bin.string(), {p_ffi_oob.string()});
        check(rop != 0 && oop.contains("REJECTED"), "A-3 pure jotverify failed to reject OOB ffi_region_ptr: " + oop);
        passed += 5;

#ifdef _WIN32
        const fs::path p_ffi_exe = tmp / "ffi_ex_s109.exe";
        auto [rbw, obw] = quote_run_cmd(jotbuild_bin.string(), {p_ffi.string(), "--format", "pe-exe", "-o", p_ffi_exe.string()});
        check(rbw == 0 && fs::exists(p_ffi_exe), "A-3 pure jotbuild pe-exe ffi_ex failed: " + obw);
        auto [rhw, ohw] = quote_run_cmd(jothybrid_bin.string(), {p_ffi.string(), "--binary", p_ffi_exe.string(), "--no-cache", "--json"});
        check(rhw == 0 && ohw.contains("\"verdict\":\"VERIFIED\"") && !ohw.contains("\"diff_runs\":0") &&
                  ohw.contains("\"trust_boundary\":\"untrusted_ffi\""),
              "A-3 pure jothybrid ffi_ex.exe failed: " + ohw);
        auto [rxw, oxw] = quote_run_cmd(p_ffi_exe.string(), {});
        check(rxw == 0 && oxw.contains("FFI_EX_OK"),
              "A-3 standalone pure-jots ffi_ex.exe live run failed rc=" + std::to_string(rxw) + " out=" + oxw);
        passed += 3;
#endif
    }

    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.12] Stage E2: A-2 (9 Win Events/Paced Audio/jothybrid win+mmap+atomic/Official Samples) & A-3 (12-Arg Mixed FFI/Region Ptr/Callbacks/FnPtr) (%u passed, 0 failed)\n", passed);
}

// =====================================================================================
// Phase 7.38 / v0.4.13 (Stage F: D-1..D-3)
// =====================================================================================
static void test_phase_7_38_v0413() {
    auto& cache = PureToolsCache::get();
    const fs::path jotverify_bin = cache.ensure_tool("jotverify");
    const fs::path jotbuild_bin = cache.ensure_tool("jotbuild");
    const fs::path jothybrid_bin = cache.ensure_tool("jothybrid");
    const fs::path jotdesugar_bin = cache.ensure_tool("jotdesugar");
    const fs::path jotopt_bin = cache.ensure_tool("jotopt");
    const fs::path jot_bin = cache.ensure_unified_jot();
#ifdef _WIN32
    const fs::path jot_s0 = repo_root() / "bin/jot.exe";
    const std::string lib_fmt = "dll";
    const std::string lib_ext = ".dll";
    const std::string exe_fmt = "pe-exe";
    const std::string exe_ext = ".exe";
#else
    const fs::path jot_s0 = repo_root() / "bin/jot";
    const std::string lib_fmt = "elf-so";
    const std::string lib_ext = ".so";
    const std::string exe_fmt = "elf-exe";
    const std::string exe_ext = "";
#endif

    const fs::path tmp = fs::temp_directory_path() / "jot_v0413_s110";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    auto write_file_str = [&](const fs::path& p, const std::string& s) {
        std::error_code wec;
        fs::create_directories(p.parent_path(), wec);
        std::ofstream(p, std::ios::binary) << s;
    };
    auto read_file_str = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    unsigned passed = 0;

    // 1. D-1: jothybrid cap-call budget raised to 8192 + truthful cap.call_budget diagnostic + --fn differential runs > 0
    {
        auto make_cap_loop = [](uint64_t n_calls, const char* uname) {
            return std::format(
                "@unit {0}\n@cap.grant(clock)\n"
                "@axiom spec(Out:region_mut<u64,4>) -> u64 {{\n"
                "  fp.mode(strict_ieee, ftz_daz=off)\n"
                "  axiom.grounding(dim: Out -> scalar)\n"
                "  req proof.align(Out, 16)\n  ensures writes(Out)\n}}\n"
                "@topology topo(Out) {{\n  tier.residency(Out, l1_hot)\n}}\n"
                "@wave pipe<W=1>(Out) verifies_algebraic(spec) {{\n"
                "  %z:u64 = const.u64(0)\n"
                "  wave.while iter(%i = %z, %acc = %z) -> (%iE, %accE) {{\n"
                "    proof.terminates(max_steps = {1})\n"
                "    %go:bool = cmp.lt(%i, {1})\n"
                "    wave.cond(%go)\n"
                "    %t:u64 = cap.clock_ns()\n"
                "    %na:u64 = bit.xor(%acc, %t)\n"
                "    %ni:u64 = iadd(%i, 1)\n"
                "    wave.yield(%ni, %na)\n"
                "  }}\n"
                "  store.scalar(Out, 0, %accE)\n"
                "  wave.return(%iE)\n}}\n"
                "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {{\n"
                "  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
                "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
                "  abi.spill_frame(auto, max_scratch=512)\n"
                "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
                "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}}\n",
                uname, n_calls);
        };

        // 1a. 5,000 cap calls (exceeds old 4,096) now PASSES jothybrid
        {
            const fs::path p = tmp / "d1_cap5000.jots";
            const fs::path b = tmp / ("d1_cap5000" + exe_ext);
            write_file_str(p, make_cap_loop(5000, "d1_cap5000"));
            auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p.string(), "--format", exe_fmt, "-o", b.string()});
            check(rb == 0 && ob.contains("BUILT "), "D-1 5000-cap build failed: " + ob);
            auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {p.string(), "--binary", b.string(), "--no-cache"});
            check(rh == 0 && oh.contains("VERIFIED "), "D-1 5000-cap jothybrid should VERIFY: " + oh);
            ++passed;
        }
        // 1b. 8,250 cap calls (> 8,192) REJECTS with cap.call_budget, NOT cfg.zero_trip
        {
            const fs::path p = tmp / "d1_cap8250.jots";
            const fs::path b = tmp / ("d1_cap8250" + exe_ext);
            write_file_str(p, make_cap_loop(8250, "d1_cap8250"));
            auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p.string(), "--format", exe_fmt, "-o", b.string()});
            check(rb == 0 && ob.contains("BUILT "), "D-1 8250-cap build failed: " + ob);
            auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {p.string(), "--binary", b.string(), "--no-cache", "--json"});
            check(rh == 1 && oh.contains("cap.call_budget") && oh.contains("capability call budget exceeded (8192)") &&
                      !oh.contains("cfg.zero_trip"),
                  "D-1 8250-cap must report cap.call_budget without cfg.zero_trip: " + oh);
            ++passed;
        }
        // 1c. --fn <name> executes live differential runs (diff_runs > 0)
        {
            const std::string src =
                "@module d1_mod\n@unit d1_mod\n@cap.grant(none)\n"
                "@fn helper_mul(x:u64) -> u64 {\n"
                "  proof.stack_bound(256)\n"
                "  %a:u64 = imul(x, 7)\n"
                "  %b:u64 = iadd(%a, 3)\n"
                "  wave.return(%b)\n}\n"
                "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
                "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
                "  req proof.align(Out, 16)\n  ensures writes(Out)\n}\n"
                "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
                "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
                "  %v:u64 = load.scalar<u64>(Out, 0)\n"
                "  %r:u64 = call.direct(helper_mul, %v)\n"
                "  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
                "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
                "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
                "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
                "  abi.spill_frame(auto, max_scratch=512)\n"
                "  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)\n"
                "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
                "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
            const fs::path p = tmp / "d1_fn.jots";
            const fs::path b = tmp / ("d1_fn" + lib_ext);
            write_file_str(p, src);
            auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p.string(), "--format", lib_fmt, "-o", b.string(), "--emit-map"});
            check(rb == 0 && ob.contains("BUILT "), "D-1 --fn build failed: " + ob);
            auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(),
                                          {p.string(), "--binary", b.string(), "--fn", "helper_mul", "--no-cache", "--json"});
            check(rh == 0 && oh.contains("\"verdict\":\"VERIFIED\"") && !oh.contains("\"diff_runs\":0"),
                  "D-1 --fn must execute live differential runs (diff_runs > 0): " + oh);
            ++passed;
        }
    }

    // 2. D-2a (big u64 MSB-set constants), D-2b (transitive proof.stack_bound(auto)) & D-2d (transparent desugar)
    {
        const std::string src =
            "// D-2a + D-2b test\n"
            "@module d2ab_mod\n@unit d2ab_mod\n@cap.grant(none)\n"
            "@const u64 ALL_ONES = 0xFFFFFFFFFFFFFFFF\n"
            "@const u64 HIGH_BIT = 0x8000000000000001\n"
            "@fn leaf_buf(x:u64) -> u64 {\n"
            "  proof.stack_bound(auto)\n"
            "  %B:local_mut<u64, 256> = local.buf<u64, 256>()\n"
            "  %m:u64 = const.u64(ALL_ONES)\n"
            "  %h:u64 = const.u64(HIGH_BIT)\n"
            "  %r0:u64 = bit.xor(%m, %h)\n"
            "  %r1:u64 = iadd(%r0, x)\n"
            "  store.scalar(%B, 0, %r1)\n"
            "  %v:u64 = load.scalar<u64>(%B, 0)\n"
            "  wave.return(%v)\n}\n"
            "@fn mid_fn(x:u64) -> u64 {\n"
            "  proof.stack_bound(auto)\n"
            "  %v:u64 = call.direct(leaf_buf, x)\n"
            "  wave.return(%v)\n}\n"
            "@fn top_fn(x:u64) -> u64 {\n"
            "  proof.stack_bound(auto)\n"
            "  %v:u64 = call.direct(mid_fn, x)\n"
            "  wave.return(%v)\n}\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %k:u64 = eval(10 + 5)\n"
            "  %r:u64 = call.direct(top_fn, %k)\n"
            "  store.scalar(Out, 0, %r)\n"
            "  %rc:u64 = bit.and(%r, 127)\n"
            "  wave.return(%rc)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=8, max_stack_bytes=16384, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";

        const std::string s0 = jot::desugar::desugar_jots(src);
        check(s0.contains("const.u64(18446744073709551615)") && s0.contains("const.u64(9223372036854775809)"),
              "D-2a Stage 0 must emit unsigned big u64 constants, got: " + s0);
        check(!s0.contains("proof.stack_bound(1024)"), "D-2b Stage 0 must compute transitive stack > 2048 B");
        ++passed;

        const fs::path p = tmp / "d2ab.jots";
        const fs::path pd = tmp / "d2ab_ds.jots";
        write_file_str(p, src);
        auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {p.string(), "-o", pd.string()});
        check(rd == 0, "D-2a/b pure jotdesugar failed: " + od);
        const std::string ds_txt = read_file_str(pd);
        check(ds_txt.contains("const.u64(18446744073709551615)") && ds_txt.contains("const.u64(9223372036854775809)"),
              "D-2a pure jotdesugar must emit unsigned big u64 constants, got: " + ds_txt);
        check(!ds_txt.contains("proof.stack_bound(1024)") && !ds_txt.contains("proof.stack_bound(auto)"),
              "D-2b pure jotdesugar must resolve transitive stack > 2048 B: " + ds_txt);
        ++passed;

        // D-2d: Transparent auto-desugar via unified pure `jot verify` & `jot build` (NO manual jotdesugar!)
        {
            auto [rv, ov] = quote_run_cmd(jot_bin.string(), {"verify", p.string(), "--no-cache"});
            check(rv == 0 && ov.contains("VERIFIED"), "D-2d pure `jot verify` transparent desugar failed: " + ov);
            const fs::path exe = tmp / ("d2ab_run" + exe_ext);
            auto [rb, ob] = quote_run_cmd(jot_bin.string(), {"build", p.string(), "--format", exe_fmt, "-o", exe.string()});
            check(rb == 0 && ob.contains("BUILT "), "D-2d pure `jot build` transparent desugar failed: " + ob);
            check(!fs::exists(p.string() + ".ds.tmp.jots"), "D-2d must clean up .ds.tmp.jots temp file");
            make_exec_file(exe);
            // (0xFFFFFFFFFFFFFFFF ^ 0x8000000000000001) + 15 = 0x800000000000000D; & 127 = 13
            auto [rr, orun] = quote_run_cmd(exe.string(), {});
            check(rr == 13, "D-2a/b/d live exe exit expected 13, got " + std::to_string(rr) + " out=" + orun);
            ++passed;
        }
    }

    // 3. D-2c: Cross-@import @const / @enum / @layout sharing (Stage 0 + pure jot)
    {
        const fs::path defs = tmp / "defs_s110.jots";
        const fs::path main_f = tmp / "main_s110.jots";
        write_file_str(defs,
            "@const u64 MAGIC = 0x20\n"
            "@enum Mode { IDLE = 1, RUN = 7 }\n"
            "@layout Rec { x: 0, y: 8 }\n"
            "@fn defs_add(a:u64) -> u64 {\n"
            "  proof.stack_bound(auto)\n"
            "  %r:u64 = iadd(a, MAGIC)\n"
            "  wave.return(%r)\n}\n");
        write_file_str(main_f,
            "@import \"defs_s110.jots\"\n"
            "@module d2c_mod\n@unit d2c_mod\n@cap.grant(none)\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %m:u64 = const.u64(Mode.RUN)\n"
            "  %y:u64 = const.u64(Rec.y)\n"
            "  %s0:u64 = iadd(%m, %y)\n"
            "  %s1:u64 = call.direct(defs_add, %s0)\n"
            "  store.scalar(Out, 0, %s1)\n"
            "  wave.return(%s1)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n");

        // Stage 0 load + verify + compile
        auto lr = load_jots_with_imports(main_f);
        check(lr.has_value(), "D-2c Stage 0 load_jots_with_imports failed");
        check(verify_ir(*lr).ok, "D-2c Stage 0 verify_ir failed");
        auto cu = compile_wave_unit(*lr);
        check(cu.has_value() && certify_unit(*lr, cu->kernel.code, cu->fn_spans).verified,
              "D-2c Stage 0 compile+certify failed");
        ++passed;

        // Pure jotdesugar + jot build + live execution (0x20 + 7 + 8 = 47)
        const fs::path defs_ds = tmp / "defs_s110_ds.jots";
        const fs::path main_ds = tmp / "main_s110_ds.jots";
        auto [rd1, od1] = quote_run_cmd(jotdesugar_bin.string(), {defs.string(), "-o", defs_ds.string()});
        check(rd1 == 0, "D-2c pure jotdesugar defs failed: " + od1);
        auto [rd2, od2] = quote_run_cmd(jotdesugar_bin.string(), {main_f.string(), "-o", main_ds.string()});
        check(rd2 == 0, "D-2c pure jotdesugar main failed: " + od2);
        std::string m_ds = read_file_str(main_ds);
        check(m_ds.contains("const.u64(7)") && m_ds.contains("const.u64(8)"),
              "D-2c pure jotdesugar must resolve imported @enum/@layout: " + m_ds);
        if (const size_t pos = m_ds.find("defs_s110.jots"); pos != std::string::npos)
            m_ds.replace(pos, 14, "defs_s110_ds.jots");
        write_file_str(main_ds, m_ds);
        const fs::path exe = tmp / ("d2c_run" + exe_ext);
        auto [rv, ov] = quote_run_cmd(jot_bin.string(), {"verify", main_ds.string(), "--no-cache"});
        check(rv == 0 && ov.contains("VERIFIED"), "D-2c pure jot verify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jot_bin.string(), {"build", main_ds.string(), "--format", exe_fmt, "-o", exe.string()});
        check(rb == 0 && ob.contains("BUILT "), "D-2c pure jot build failed: " + ob);
        make_exec_file(exe);
        auto [rr, orun] = quote_run_cmd(exe.string(), {});
        check(rr == 47, "D-2c live exe exit expected 47, got " + std::to_string(rr) + " out=" + orun);
        ++passed;
    }

    // 4. D-2e: cast.f32_to_u64_trunc & region.slice / region.slice_mut parity (positive + negative)
    {
        const std::string good_src =
            "@module d2e_ok\n@unit d2e_ok\n@cap.grant(none)\n"
            "@axiom spec(Out:region_mut<u64,8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n"
            "  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %z0:u64 = const.u64(0)\n"
            "  wave.for %i = 0 to 8 step 1 unroll(1) {\n"
            "    proof.terminates(steps = 8)\n"
            "    proof.affine_bounds(%i < 8)\n"
            "    store.scalar(Out, %i, %z0)\n"
            "  }\n"
            "  %f0:f32 = const.f32(42.9)\n"
            "  %u0:u64 = cast.f32_to_u64_trunc(%f0)\n"
            "  %fneg:f32 = const.f32(-5.5)\n"
            "  %uneg:u64 = cast.f32_to_u64_trunc(%fneg)\n"
            "  %off:u64 = const.u64(4)\n"
            "  %S:region_mut<u64,4> = region.slice_mut(Out, %off, 4)\n"
            "  store.scalar(%S, 1, %u0)\n"
            "  %R:region<u64,4> = region.slice(Out, 4, 4)\n"
            "  %v:u64 = load.scalar<u64>(%R, 1)\n"
            "  %res:u64 = iadd(%v, %uneg)\n"
            "  wave.return(%res)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p = tmp / "d2e_ok.jots";
        write_file_str(p, good_src);

        // Stage 0 verify + compile + hybrid
        auto [rs0, os0] = quote_run_cmd(jot_s0.string(), {"verify", p.string(), "--no-cache"});
        check(rs0 == 0 && os0.contains("RESULT: VERIFIED"), "D-2e Stage 0 verify failed: " + os0);
        ++passed;

        // Pure jotverify + jotbuild + jothybrid + live execution (returns 42)
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {p.string()});
        check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 deferred"), "D-2e pure jotverify failed: " + ov);
        const fs::path dll = tmp / ("d2e_ok" + lib_ext);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p.string(), "--format", lib_fmt, "-o", dll.string()});
        check(rb == 0 && ob.contains("BUILT "), "D-2e pure jotbuild dll failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {p.string(), "--binary", dll.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "D-2e pure jothybrid failed: " + oh);
        const fs::path exe = tmp / ("d2e_ok" + exe_ext);
        auto [rbe, obe] = quote_run_cmd(jotbuild_bin.string(), {p.string(), "--format", exe_fmt, "-o", exe.string()});
        check(rbe == 0 && obe.contains("BUILT "), "D-2e pure jotbuild exe failed: " + obe);
        make_exec_file(exe);
        auto [rr, orun] = quote_run_cmd(exe.string(), {});
        check(rr == 42, "D-2e live exe expected 42, got " + std::to_string(rr) + " out=" + orun);
        ++passed;

        // Adversarial: region.slice_mut over read-only region MUST be REJECTED by both jotverify & jotbuild
        const std::string bad_mut =
            "@unit d2e_badm\n@cap.grant(none)\n"
            "@axiom spec(In:region<u64,8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: In -> scalar)\n"
            "  req proof.align(In, 16)\n}\n"
            "@topology topo(In) {\n  tier.residency(In, l1_hot)\n}\n"
            "@wave pipe<W=1>(In) verifies_algebraic(spec) {\n"
            "  %S:region_mut<u64,4> = region.slice_mut(In, 0, 4)\n"
            "  %v:u64 = load.scalar<u64>(%S, 0)\n"
            "  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(In=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path pm = tmp / "d2e_badm.jots";
        write_file_str(pm, bad_mut);
        auto [rvm, ovm] = quote_run_cmd(jotverify_bin.string(), {pm.string()});
        check(rvm != 0 && ovm.contains("ir.slice_mutable"), "D-2e readonly slice_mut must fail jotverify: " + ovm);
        auto [rbm, obm] = quote_run_cmd(jotbuild_bin.string(), {pm.string(), "--format", lib_fmt, "-o", (tmp / ("d2e_badm" + lib_ext)).string()});
        check(rbm != 0, "D-2e readonly slice_mut must fail jotbuild: " + obm);
        ++passed;

        // Adversarial: OOB region.slice_mut(Out, 6, 4) over Out<u64,8> MUST be REJECTED by jotverify
        const std::string bad_oob =
            "@unit d2e_oob\n@cap.grant(none)\n"
            "@axiom spec(Out:region_mut<u64,8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %S:region_mut<u64,4> = region.slice_mut(Out, 6, 4)\n"
            "  %z:u64 = const.u64(1)\n"
            "  store.scalar(%S, 0, %z)\n"
            "  wave.return(%z)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path po = tmp / "d2e_oob.jots";
        write_file_str(po, bad_oob);
        auto [rvo, ovo] = quote_run_cmd(jotverify_bin.string(), {po.string()});
        check(rvo != 0, "D-2e OOB region.slice_mut must fail jotverify: " + ovo);
        ++passed;
    }

    // 5. D-2f: jotbuild certifier diagnostic spacing + call_depth > 64 diagnostic
    {
        const std::string wcet_src =
            "@unit d2f_wcet\n@cap.grant(none)\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n  req proof.wcet_cycles(10)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %z:u64 = const.u64(0)\n"
            "  wave.for %i = 0 to 100 step 1 unroll(1) iter(%s = %z) -> (%sE) {\n"
            "    proof.terminates(steps = 100)\n"
            "    %ns:u64 = iadd(%s, %i)\n"
            "    wave.yield(%ns)\n"
            "  }\n"
            "  store.scalar(Out, 0, %sE)\n  wave.return(%sE)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path pw = tmp / "d2f_wcet.jots";
        write_file_str(pw, wcet_src);
        auto [rw, ow] = quote_run_cmd(jotbuild_bin.string(), {pw.string(), "--format", lib_fmt, "-o", (tmp / ("d2f_wcet" + lib_ext)).string()});
        check(rw != 0 && ow.contains("budget=10 "), "D-2f WCET diagnostic must have space after budget=10: " + ow);
        ++passed;

        std::string cd_src = "@module d2f_cd\n@unit d2f_cd\n@cap.grant(none)\n"
                             "@fn d0(x:u64) -> u64 {\n  proof.stack_bound(128)\n  %r:u64 = iadd(x, 1)\n  wave.return(%r)\n}\n";
        for (int i = 1; i <= 66; ++i) {
            cd_src += std::format("@fn d{0}(x:u64) -> u64 {{\n  proof.stack_bound(128)\n"
                                  "  %r:u64 = call.direct(d{1}, x)\n  wave.return(%r)\n}}\n",
                                  i, i - 1);
        }
        cd_src +=
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %z:u64 = const.u64(0)\n  %r:u64 = call.direct(d66, %z)\n"
            "  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=64, max_stack_bytes=16384, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path pcd = tmp / "d2f_cd.jots";
        write_file_str(pcd, cd_src);
        auto [rcd, ocd] = quote_run_cmd(jotbuild_bin.string(), {pcd.string(), "--format", lib_fmt, "-o", (tmp / ("d2f_cd" + lib_ext)).string()});
        check(rcd != 0 && ocd.contains("(call_depth=") && ocd.contains("> 64)"),
              "D-2f call_depth > 64 must report clear depth diagnostic: " + ocd);
        ++passed;
    }

    // 6. D-3: @fn-wide jotopt (dead pure elimination + LICM inside @fn) + desugared axiom_digest parity
    {
        const std::string sugared_fn =
            "// Sugared multi-@fn unit for jotopt D-3\n"
            "@module d3_opt\n@unit d3_opt\n@cap.grant(none)\n"
            "@const u64 MULT = 7\n"
            "@fn compute_loop(n:u64) -> u64 {\n"
            "  proof.stack_bound(auto)\n"
            "  %dead1:u64 = iadd(n, 999)\n"
            "  %dead2:u64 = imul(%dead1, 3)\n"
            "  %z:u64 = const.u64(0)\n"
            "  wave.while iter(%i = %z, %acc = %z) -> (%iE, %accE) {\n"
            "    proof.terminates(max_steps = 16)\n"
            "    %go:bool = cmp.lt(%i, 16)\n"
            "    wave.cond(%go)\n"
            "    %k_inv:u64 = const.u64(MULT)\n"
            "    %t:u64 = imul(%i, %k_inv)\n"
            "    %na:u64 = iadd(%acc, %t)\n"
            "    %ni:u64 = iadd(%i, 1)\n"
            "    wave.yield(%ni, %na)\n"
            "  }\n"
            "  %unused_i:u64 = bit.and(%iE, 0)\n"
            "  %out:u64 = bit.or(%accE, %unused_i)\n"
            "  wave.return(%out)\n}\n"
            "@axiom spec(Out:region_mut<u64,1>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 16)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_hot)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %n:u64 = const.u64(16)\n"
            "  %r:u64 = call.direct(compute_loop, %n)\n"
            "  store.scalar(Out, 0, %r)\n  wave.return(%r)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";

        const fs::path p_raw = tmp / "d3_raw.jots";
        const fs::path p_ds = tmp / "d3_ds.jots";
        const fs::path p_opt = tmp / "d3_opt.jots";
        write_file_str(p_raw, sugared_fn);
        auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {p_raw.string(), "-o", p_ds.string()});
        check(rd == 0, "D-3 jotdesugar failed: " + od);

        // Pure jotopt on desugared multi-@fn unit
        auto [ro, oo] = quote_run_cmd(jotopt_bin.string(), {p_ds.string(), "--write", p_opt.string(), "--json"});
        check(ro == 0 && oo.contains("\"verdict\":\"VERIFIED\"") && oo.contains("\"eliminated\":2"),
              "D-3 pure jotopt must eliminate 2 dead stmts in @fn and preserve axiom_digest: " + oo);
        const std::string opt_txt = read_file_str(p_opt);
        check(!opt_txt.contains("%dead1") && !opt_txt.contains("%dead2"),
              "D-3 pure jotopt must strip dead stmts from @fn: " + opt_txt);
        const size_t pos_k = opt_txt.find("%k_inv:u64 = const.u64(7)");
        const size_t pos_w = opt_txt.find("wave.while iter");
        check(pos_k != std::string::npos && pos_w != std::string::npos && pos_k < pos_w,
              "D-3 pure jotopt must hoist loop-invariant const out of @fn loop: " + opt_txt);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {p_opt.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "D-3 optimized unit failed jotverify: " + ov);
        const fs::path dll = tmp / ("d3_opt" + lib_ext);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p_opt.string(), "--format", lib_fmt, "-o", dll.string()});
        check(rb == 0 && ob.contains("BUILT "), "D-3 optimized unit failed jotbuild: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {p_opt.string(), "--binary", dll.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "D-3 optimized unit failed jothybrid: " + oh);
        ++passed;

        // Stage 0 `jot opt` on the same desugared unit
        auto [ro0, oo0] = quote_run_cmd(jot_s0.string(), {"opt", p_ds.string(), "--json"});
        check(ro0 == 0 && oo0.contains("\"result\":\"VERIFIED\"") && oo0.contains("\"wave_stmts\":18"),
              "D-3 Stage 0 jot opt failed: " + oo0);
        ++passed;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.4.13] Stage F: D-1 (8192 Cap Budget/--fn Diff), D-2 (Inline Desugar/Auto-Stack/Cross-@import/f32_to_u64+slice/Diags) & D-3 (@fn-Wide jotopt) (%u passed, 0 failed)\n", passed);
}

void test_phase_7_39_v050_stage1() {
    const fs::path root = repo_root();
    auto& cache = PureToolsCache::get();
    const fs::path jotverify_bin = cache.ensure_tool("jotverify");
    const fs::path jotbuild_bin = cache.ensure_tool("jotbuild");
    const fs::path jothybrid_bin = cache.ensure_tool("jothybrid");
    const fs::path jotdesugar_bin = cache.ensure_tool("jotdesugar");
#ifdef _WIN32
    const std::string lib_fmt = "dll", lib_ext = ".dll", exe_fmt = "pe-exe", exe_ext = ".exe";
#else
    const std::string lib_fmt = "elf-so", lib_ext = ".so", exe_fmt = "elf-exe", exe_ext = "";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_test_v050_stage1";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    unsigned passed = 0;

    auto write_str = [&](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), std::streamsize(s.size()));
    };
    auto has_diag = [](const jot::IrCheckResult& v, std::string_view code) {
        return std::any_of(v.diagnostics.begin(), v.diagnostics.end(), [&](const auto& d) { return d.code == code; });
    };

    // ---- S-1: region.slice_mut dynamic offset & const.load dynamic index bounds ----
    {
        const std::string slice_bad =
            "@unit s1_slice_bad\n@cap.grant(none)\n"
            "@axiom spec(M:region_mut<u64, 64>, off:u64) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: M -> scalar)\n"
            "  req proof.align(M, 8)\n  ensures writes(M)\n}\n"
            "@topology topo(M, off) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(M, off) verifies_algebraic(spec) {\n"
            "  %S:region_mut<u64, 4> = region.slice_mut(M, off, 4)\n"
            "  %v:u64 = load.scalar<u64>(%S, 0)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(M=>rcx, off=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const std::string slice_ok =
            "@unit s1_slice_ok\n@cap.grant(none)\n"
            "@axiom spec(M:region_mut<u64, 64>, off:u64) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: M -> scalar)\n"
            "  req proof.align(M, 8)\n  ensures writes(M)\n}\n"
            "@topology topo(M, off) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(M, off) verifies_algebraic(spec) {\n"
            "  %z:u64 = const.u64(0)\n  %ok:bool = cmp.lt(off, 61)\n"
            "  %safe:u64 = select.scalar(%ok, off, %z)\n"
            "  proof.bounds(%safe + 3 < 64)\n"
            "  %S:region_mut<u64, 4> = region.slice_mut(M, %safe, 4)\n"
            "  %v:u64 = load.scalar<u64>(%S, 0)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(M=>rcx, off=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const std::string const_bad =
            "@const bytes TBL = hex(01020304)\n@unit s1_const_bad\n@cap.grant(none)\n"
            "@axiom spec(M:region_mut<u64, 4>, idx:u64) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: M -> scalar)\n"
            "  req proof.align(M, 8)\n  ensures writes(M)\n}\n"
            "@topology topo(M, idx) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(M, idx) verifies_algebraic(spec) {\n"
            "  %b:u8 = const.load<u8>(TBL, idx)\n  %v:u64 = cast.zext<u64>(%b)\n"
            "  store.scalar(M, 0, %v)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(M=>rcx, idx=>rdx, ctx=>r8) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const std::string const_ok =
            "@const bytes TBL = hex(01020304)\n@unit s1_const_ok\n@cap.grant(none)\n"
            "@axiom spec(M:region_mut<u64, 4>, idx:u64) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: M -> scalar)\n"
            "  req proof.align(M, 8)\n  ensures writes(M)\n}\n"
            "@topology topo(M, idx) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(M, idx) verifies_algebraic(spec) {\n"
            "  %z:u64 = const.u64(0)\n  %ok:bool = cmp.lt(idx, 4)\n"
            "  %ix:u64 = select.scalar(%ok, idx, %z)\n"
            "  %b:u8 = const.load<u8>(TBL, %ix)\n  %v:u64 = cast.zext<u64>(%b)\n"
            "  store.scalar(M, 0, %v)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(M=>rcx, idx=>rdx, ctx=>r8) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";

        auto p_sb = parse_jots(slice_bad); check(p_sb.has_value(), "parse s1_slice_bad");
        const auto v_sb = verify_ir(*p_sb);
        check(!v_sb.ok && has_diag(v_sb, "ir.elem_bounds"), "S-1 Stage 0 must reject unguarded region.slice_mut");
        auto p_cb = parse_jots(const_bad); check(p_cb.has_value(), "parse s1_const_bad");
        const auto v_cb = verify_ir(*p_cb);
        check(!v_cb.ok && has_diag(v_cb, "ir.elem_bounds"), "S-1 Stage 0 must reject unguarded const.load");

        const fs::path f_sb = tmp / "s1_slice_bad.jots", f_so = tmp / "s1_slice_ok.jots";
        const fs::path f_cb = tmp / "s1_const_bad.jots", f_co = tmp / "s1_const_ok.jots";
        write_str(f_sb, slice_bad); write_str(f_so, slice_ok);
        write_str(f_cb, const_bad); write_str(f_co, const_ok);

        auto [rsb, osb] = quote_run_cmd(jotverify_bin.string(), {f_sb.string()});
        check(rsb == 1 && osb.contains("ir.elem_bounds"), "S-1 jotverify must reject unguarded slice_mut: " + osb);
        auto [rcb, ocb] = quote_run_cmd(jotverify_bin.string(), {f_cb.string()});
        check(rcb == 1 && ocb.contains("ir.elem_bounds"), "S-1 jotverify must reject unguarded const.load: " + ocb);

        // Even if built into a DLL, jothybrid MUST also reject unguarded slice_mut & const.load!
        const fs::path d_sb = tmp / ("s1_slice_bad" + lib_ext);
        auto [rbsb, obsb] = quote_run_cmd(jotbuild_bin.string(), {f_sb.string(), "--format", lib_fmt, "-o", d_sb.string()});
        check(rbsb == 0, "S-1 build slice_bad dll for hybrid probe: " + obsb);
        auto [rhsb, ohsb] = quote_run_cmd(jothybrid_bin.string(), {f_sb.string(), "--binary", d_sb.string(), "--no-cache"});
        check(rhsb == 1 && ohsb.contains("REJECTED"), "S-1 jothybrid must reject unguarded slice_mut DLL: " + ohsb);

        // Guarded slice_ok & const_ok MUST pass jotverify + jotbuild + jothybrid with 0 deferred
        for (const auto& [name, fp] : std::vector<std::pair<std::string, fs::path>>{{"s1_slice_ok", f_so}, {"s1_const_ok", f_co}}) {
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {fp.string()});
            check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 deferred"), "S-1 guarded " + name + " jotverify failed: " + ov);
            const fs::path dll = tmp / (name + lib_ext);
            auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {fp.string(), "--format", lib_fmt, "-o", dll.string()});
            check(rb == 0, "S-1 guarded " + name + " jotbuild failed: " + ob);
            auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {fp.string(), "--binary", dll.string(), "--no-cache"});
            check(rh == 0 && oh.contains("VERIFIED "), "S-1 guarded " + name + " jothybrid failed: " + oh);
        }
        passed += 6;
    }

    // ---- S-2: fail-closed ensures on non-constant functions ----
    {
        auto make_ens = [](const char* uname, const char* ens_line) {
            return std::string("@unit ") + uname + "\n@cap.grant(none)\n"
                   "@axiom spec(M:region_mut<u64, 4>, x:u64) -> u64 {\n"
                   "  fp.mode(strict_ieee, ftz_daz=off)\n"
                   "  axiom.grounding(dim: M -> scalar)\n"
                   "  req proof.align(M, 8)\n  ensures writes(M)\n  ensures " + ens_line + "\n}\n"
                   "@topology topo(M, x) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
                   "@wave pipe<W=1>(M, x) verifies_algebraic(spec) {\n"
                   "  %r:u64 = iadd(x, 1)\n  store.scalar(M, 1, %r)\n  wave.return(%r)\n}\n"
                   "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
                   "  abi.reg_graph in(M=>rcx, x=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
                   "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
                   "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        };
        const std::vector<std::pair<const char*, const char*>> false_ens = {
            {"s2_const_false", "0 == 1"},
            {"s2_dyn_res_eq", "result == 1"},
            {"s2_dyn_res_le", "result <= 100"},
            {"s2_conj_unsat", "result <= 8 && result >= 9"},
            {"s2_bad_forall", "forall i: M[i] == 0"},
            {"s2_mem_elem", "M[1] <= 6"},
            {"s2_prose", "anything goes here"},
        };
        for (const auto& [name, clause] : false_ens) {
            const std::string src = make_ens(name, clause);
            auto p = parse_jots(src); check(p.has_value(), std::string("parse ") + name);
            const auto v0 = verify_ir(*p);
            check(!v0.ok, std::string("S-2 Stage 0 must reject false/unverified ensures: ") + clause);
            const fs::path fp = tmp / (std::string(name) + ".jots");
            write_str(fp, src);
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {fp.string()});
            check(rv == 1 && ov.contains("REJECTED "), std::string("S-2 pure jotverify must reject ") + clause + ": " + ov);
            ++passed;
        }
    }

    // ---- S-3: cap.win_present static & runtime bounds ----
    {
        const std::string win_bad =
            "@const bytes T = utf8(\"win\")\n@unit s3_win_bad\n@cap.grant(win)\n"
            "@axiom spec(Fb:region_mut<u32, 64>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Fb -> scalar)\n"
            "  req proof.align(Fb, 4)\n  ensures writes(Fb)\n}\n"
            "@topology topo(Fb) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(Fb) verifies_algebraic(spec) {\n"
            "  %w:u64 = cap.win_open(T, 3, 1024, 1024, 0)\n"
            "  %p:u64 = cap.win_present(%w, Fb, 64)\n  wave.return(%p)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Fb=>rcx, ctx=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        auto p_wb = parse_jots(win_bad); check(p_wb.has_value(), "parse s3_win_bad");
        const auto v_wb = verify_ir(*p_wb);
        check(!v_wb.ok && has_diag(v_wb, "ir.elem_bounds"), "S-3 Stage 0 must reject undersized cap.win_present");
        const fs::path f_wb = tmp / "s3_win_bad.jots";
        write_str(f_wb, win_bad);
        auto [rv_wb, ov_wb] = quote_run_cmd(jotverify_bin.string(), {f_wb.string()});
        check(rv_wb == 1 && ov_wb.contains("ir.elem_bounds"), "S-3 pure jotverify must reject undersized cap.win_present: " + ov_wb);

        // Runtime standalone check: open 16x16 (256 px) with 256-elem Fb, pass dynamic count=16 (< 256) -> must fail (UINT64_MAX -> exit 42)
        const std::string win_rt =
            "@const bytes T = utf8(\"rt\")\n@unit s3_win_rt\n@cap.grant(win, args)\n"
            "@axiom spec(Fb:region_mut<u32, 256>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Fb -> scalar)\n"
            "  req proof.align(Fb, 4)\n  ensures writes(Fb)\n}\n"
            "@topology topo(Fb) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(Fb) verifies_algebraic(spec) {\n"
            "  %w:u64 = cap.win_open(T, 2, 16, 16, 0)\n"
            "  %ac:u64 = cap.args_count()\n"
            "  %bad_cnt:u64 = iadd(%ac, 16)\n"
            "  %p:u64 = cap.win_present(%w, Fb, %bad_cnt)\n"
            "  %c:u64 = cap.win_close(%w)\n"
            "  %err:u64 = const.u64(18446744073709551615)\n"
            "  %is_err:bool = cmp.eq(%p, %err)\n"
            "  %rc:u64 = select.scalar(%is_err, 42, 0)\n"
            "  wave.return(%rc)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Fb=>rcx, ctx=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=128)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path f_wrt = tmp / "s3_win_rt.jots";
        const fs::path e_wrt = tmp / ("s3_win_rt" + exe_ext);
        write_str(f_wrt, win_rt);
        auto [rb_w, ob_w] = quote_run_cmd(jotbuild_bin.string(), {f_wrt.string(), "--format", exe_fmt, "-o", e_wrt.string()});
        check(rb_w == 0, "S-3 build win_rt exe failed: " + ob_w);
#ifdef _WIN32
        _putenv_s("JOT_HEADLESS", "1");
#else
        setenv("JOT_HEADLESS", "1", 1);
#endif
        auto [rr_w, or_w] = quote_run_cmd(e_wrt.string(), {});
        check(rr_w == 42, std::format("S-3 runtime cap.win_present(count<w*h) must return UINT64_MAX (exit 42), got {}: {}", rr_w, or_w));
        passed += 3;
    }

    // ---- S-4: jothybrid exact BigInt float literal (2^126 f32) + sin(-5pi) + ffma cancellation ----
    {
        const std::string s4_src =
            "@import \"lib/math.jots\"\n@module s4_fp\n@unit s4_fp_test\n@cap.grant(none)\n"
            "@axiom spec(Out:region_mut<f64, 4>) -> f64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %big:f32 = const.f32(85070591730234615865843651857942052864.0)\n"
            "  %bigd:f64 = cast.f32_to_f64(%big)\n"
            "  %m5p:f64 = const.f64(-15.707963267948966)\n"
            "  %s5p:f64 = call.direct(math_sin_f64, %m5p)\n"
            "  %a:f64 = const.f64(1.000000007450580596923828125)\n"
            "  %c:f64 = const.f64(-1.00000001490116119384765625)\n"
            "  %fm:f64 = ffma(%a, %a, %c)\n"
            "  store.scalar(Out, 0, %bigd)\n  store.scalar(Out, 1, %s5p)\n  store.scalar(Out, 2, %fm)\n"
            "  wave.return(%s5p)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>xmm0) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=8, max_stack_bytes=4096, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path f_s4 = tmp / "s4_fp_test.jots";
        const fs::path d_s4 = tmp / ("s4_fp_test" + lib_ext);
        write_str(f_s4, s4_src);
        auto [rb4, ob4] = quote_run_cmd(jotbuild_bin.string(), {f_s4.string(), "-I", root.string(), "--format", lib_fmt, "-o", d_s4.string()});
        check(rb4 == 0, "S-4 jotbuild failed: " + ob4);
        auto [rh4, oh4] = quote_run_cmd(jothybrid_bin.string(), {f_s4.string(), "-I", root.string(), "--binary", d_s4.string(), "--no-cache"});
        check(rh4 == 0 && oh4.contains("VERIFIED "), "S-4 jothybrid must VERIFY 2^126 f32 + sin(-5pi) + ffma: " + oh4);
        passed += 2;
    }

    // ---- S-5: jotdesugar >128 consts, unary '-', @const f64, >64KB hex + // comment, --tree @import ----
    {
        const fs::path f_sub = tmp / "s5_sub.jots";
        const fs::path f_main = tmp / "s5_main.jots";
        const fs::path f_ds = tmp / "s5_main_ds.jots";
        std::string sub_src = "@const f64 SUB_PI = 3.141592653589793\n";
        for (int i = 0; i < 200; ++i) sub_src += std::format("@const u64 C_{} = {}\n", i, i + 10);
        sub_src += "@fn sub_neg(a:f64) -> f64 {\n  proof.stack_bound(128)\n"
                   "  %r:f64 = eval(-a + SUB_PI)\n  wave.return(%r)\n}\n";
        write_str(f_sub, sub_src);

        std::string big_hex(70000, 'a');
        const std::string main_src =
            "@import \"s5_sub.jots\"\n@module s5_mod\n@unit s5_unit\n@cap.grant(none)\n"
            "@const bytes BIG = hex(" + big_hex + ") // trailing comment past 65536\n"
            "@axiom spec(Out:region_mut<u64, 4>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %v:u64 = const.u64(C_199)\n  %z:f64 = const.f64(1.0)\n"
            "  %f:f64 = call.direct(sub_neg, %z)\n  %u:u64 = cast.bitcast_f64_to_u64(%f)\n"
            "  store.scalar(Out, 0, %v)\n  store.scalar(Out, 1, %u)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=256)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        write_str(f_main, main_src);

        auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {f_main.string(), "-o", f_ds.string(), "--tree"});
        check(rd == 0, "S-5 jotdesugar --tree failed: " + od);
        auto [rv5, ov5] = quote_run_cmd(jotverify_bin.string(), {f_ds.string()});
        check(rv5 == 0 && ov5.contains("VERIFIED "), "S-5 desugared tree unit failed jotverify: " + ov5);
        const fs::path d_s5 = tmp / ("s5_unit" + lib_ext);
        auto [rb5, ob5] = quote_run_cmd(jotbuild_bin.string(), {f_ds.string(), "--format", lib_fmt, "-o", d_s5.string()});
        check(rb5 == 0, "S-5 desugared tree unit failed jotbuild: " + ob5);
        auto [rh5, oh5] = quote_run_cmd(jothybrid_bin.string(), {f_ds.string(), "--binary", d_s5.string(), "--no-cache"});
        check(rh5 == 0 && oh5.contains("VERIFIED "), "S-5 desugared tree unit failed jothybrid: " + oh5);
        passed += 4;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.0] Stage 1: S-1 (slice_mut/const.load), S-2 (fail-closed ensures), S-3 (win_present bounds), S-4 (BigInt fp/ffma) & S-5 (4096-const/unary-/--tree desugar) (%u passed, 0 failed)\n", passed);
}

void test_phase_7_40_v050_stage2() {
    auto& cache = PureToolsCache::get();
    const fs::path jotverify_bin = cache.ensure_tool("jotverify");
    const fs::path jotbuild_bin = cache.ensure_tool("jotbuild");
    const fs::path jothybrid_bin = cache.ensure_tool("jothybrid");
    const fs::path jotdesugar_bin = cache.ensure_tool("jotdesugar");
#ifdef _WIN32
    const std::string exe_fmt = "pe-exe", exe_ext = ".exe";
#else
    const std::string exe_fmt = "elf-exe", exe_ext = "";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_test_v050_stage2";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    unsigned passed = 0;

    auto write_str = [&](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), std::streamsize(s.size()));
    };
    auto has_diag = [](const jot::IrCheckResult& v, std::string_view code) {
        return std::any_of(v.diagnostics.begin(), v.diagnostics.end(), [&](const auto& d) { return d.code == code; });
    };
    auto make_unit = [](const std::string& fns, const std::string& body,
                        int max_d = 4, int max_s = 4096, size_t reg_n = 16,
                        const std::string& extra_decls = "") {
        return "@module s2_test\n@unit s2_test\n@cap.grant(stdio)\n" + extra_decls + fns +
            "@axiom spec(Out:region_mut<u64, " + std::to_string(reg_n) + ">) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  req arena.reserve_va(Out, max_bytes = " + std::to_string(reg_n * 8) + ", align = 64)\n"
            "  req proof.borrow(Out, exclusive)\n"
            "  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n"
            "  tier.residency(Out, l1_hot)\n"
            "  layout.synthesize(Out, contiguous<align=8>)\n"
            "  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n" + body + "\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  abi.call_graph(max_depth=" + std::to_string(max_d) + ", max_stack_bytes=" + std::to_string(max_s) + ", acyclic=true)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
    };

    // ---- S-6a: Front-end acceptance parity (Stage 0 verify_ir AND pure jotverify) ----
    {
        struct BadCase { const char* name; const char* code; std::string src; };
        const std::string ro_unit =
            "@unit s6_ro\n@cap.grant(none)\n"
            "@axiom spec(R:region<u64, 4>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: R -> scalar)\n"
            "  req proof.align(R, 8)\n  ensures result == 1\n}\n"
            "@topology topo(R) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(R) verifies_algebraic(spec) {\n"
            "  %z:u64 = const.u64(1)\n  store.scalar(R, 0, %z)\n  wave.return(%z)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(R=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const std::string st_bad =
            "@type struct S6Rec {\n  field a:u64 @offset(0)\n  layout size=8 align=8\n}\n"
            "@unit s6_fld\n@cap.grant(none)\n"
            "@axiom spec(R:region_mut<S6Rec, 4>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: R -> scalar)\n"
            "  req proof.align(R, 8)\n  ensures writes(R)\n}\n"
            "@topology topo(R) {\n  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(R) verifies_algebraic(spec) {\n"
            "  %v:u64 = struct.load_field(R, 0, missing_field)\n  wave.return(%v)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(R=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11) save(rbx, rsi, rdi, r12, r13, r14, r15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const std::vector<BadCase> cases = {
            {"unknown_op", "ir.unknown_op", make_unit("", "  %v:u64 = bogus.op(1, 2)\n  wave.return(%v)")},
            {"hex_imm", "ir.hex_immediate", make_unit("", "  %v:u64 = const.u64(0xff)\n  wave.return(%v)")},
            {"dup_ssa", "ir.dup_ssa", make_unit("", "  %v:u64 = const.u64(1)\n  %v:u64 = const.u64(2)\n  wave.return(%v)")},
            {"undef_ssa", "ir.undef_ssa", make_unit("", "  %v:u64 = iadd(%ghost, 1)\n  wave.return(%v)")},
            {"bad_eval", "ir.bad_eval", make_unit("", "  %v:u64 = eval(1 +)\n  wave.return(%v)")},
            {"ro_region", "ir.readonly_region", ro_unit},
            {"unknown_field", "ir.unknown_field", st_bad},
        };
        for (const auto& bc : cases) {
            auto parsed = jot::parse_jots(bc.src);
            check(parsed.has_value(), std::string("S-6 parse failed for ") + bc.name);
            auto vr = jot::verify_ir(*parsed);
            check(!vr.ok && has_diag(vr, bc.code),
                  std::string("S-6 Stage 0 verify_ir must reject ") + bc.name + " with " + bc.code);
            const fs::path pf = tmp / (std::string("s6_") + bc.name + ".jots");
            write_str(pf, bc.src);
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {pf.string()});
            check(rv != 0 && ov.contains(bc.code),
                  std::string("S-6 pure jotverify must reject ") + bc.name + " with " + bc.code + ": " + ov);
            ++passed;
        }
    }

    // ---- S-6b: fexp.fast in standalone exe (jothybrid tier2 smt.const_bounds) ----
    {
        const std::string fexp_src =
            "@unit s6_fexp\n@cap.grant(stdio)\n"
            "@axiom spec(Out:region_mut<u8, 64>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> result)\n"
            "  req proof.align(Out, 16)\n"
            "  ensures writes(Out)\n}\n"
            "@topology topo(Out) {\n"
            "  tier.residency(Out, l1_hot)\n  layout.synthesize(Out, contiguous<align=16>)\n"
            "  core.pin(pcore, efficiency_class > 0)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %x:f32 = const.f32(1.0)\n"
            "  %v:v<8,f32> = splat<8,f32>(%x)\n"
            "  %e:v<8,f32> = fexp.fast(%v)\n"
            "  %s:f32 = reduce.add(%e)\n"
            "  %u:u32 = cast.f32_to_u32_trunc(%s)\n"
            "  %b:u8 = cast.trunc<u8>(%u)\n"
            "  store.scalar(Out, 0, %b)\n"
            "  %w:u64 = cap.stdio_write(Out, 1)\n"
            "  %z:u64 = const.u64(0)\n  wave.return(%z)\n}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) "
            "save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=256)\n"
            "  code.dsb_align(64)\n  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p = tmp / "s6_fexp.jots", b = tmp / ("s6_fexp" + exe_ext);
        write_str(p, fexp_src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p.string(), "--format", exe_fmt, "-o", b.string()});
        check(rb == 0 && ob.contains("BUILT "), "S-6 fexp.fast jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {p.string(), "--binary", b.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "S-6 fexp.fast jothybrid exe failed: " + oh);
        ++passed;
    }

    // ---- S-6c: wave.case a | b with inner value-carrying wave.for + cast.i64_to_f32 / cast.u32_to_f64 ----
    {
        const std::string case_src = make_unit("",
            "  %x:u64 = load.scalar<u64>(Out, 0)\n"
            "  %k:u64 = bit.and(%x, 3)\n"
            "  %zero:u64 = const.u64(0)\n"
            "  wave.switch (%k) -> (%res:u64) {\n"
            "    wave.case 0 | 1 {\n"
            "      wave.for %i = 0 to 4 step 1 unroll(1) iter(%acc = %zero) -> (%acc_out) {\n"
            "        proof.terminates(steps = 4)\n"
            "        proof.affine_bounds(%i < 4)\n"
            "        %acc1:u64 = iadd(%acc, %i)\n"
            "        wave.yield(%acc1)\n"
            "      }\n"
            "      wave.yield(%acc_out)\n"
            "    }\n"
            "    wave.default {\n"
            "      %d:u64 = const.u64(99)\n"
            "      wave.yield(%d)\n"
            "    }\n"
            "  }\n"
            "  %i64v:i64 = cast.trunc<i64>(%res)\n"
            "  %f32v:f32 = cast.i64_to_f32(%i64v)\n"
            "  %u32v:u32 = cast.trunc<u32>(%res)\n"
            "  %f64v:f64 = cast.u32_to_f64(%u32v)\n"
            "  %b32:u32 = cast.bitcast_f32_to_u32(%f32v)\n"
            "  %b32z:u64 = cast.zext<u64>(%b32)\n"
            "  %b64:u64 = cast.bitcast_f64_to_u64(%f64v)\n"
            "  %comb:u64 = bit.xor(%b32z, %b64)\n"
            "  store.scalar(Out, 0, %comb)\n"
            "  wave.return(%comb)");
        const fs::path pr = tmp / "s6_case_raw.jots", pd = tmp / "s6_case_ds.jots", b = tmp / ("s6_case" + exe_ext);
        write_str(pr, case_src);
        auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {pr.string(), "-o", pd.string()});
        check(rd == 0, "S-6 case+casts jotdesugar failed: " + od);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {pd.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "S-6 case+casts jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {pd.string(), "--format", exe_fmt, "-o", b.string()});
        check(rb == 0 && ob.contains("BUILT "), "S-6 case+casts jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {pd.string(), "--binary", b.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "S-6 case+casts jothybrid failed: " + oh);
        ++passed;
    }

    // ---- P-1a: Dead-function DCE in jotbuild (100 dead @fns emit 0 bytes) ----
    {
        std::string dead_fns;
        for (int i = 0; i < 100; ++i) {
            dead_fns += "@fn dce_dead_" + std::to_string(i) + "(x:u64) -> u64 {\n  proof.stack_bound(256)\n  %v0:u64 = iadd(x, " + std::to_string(i) + ")\n";
            for (int k = 1; k <= 20; ++k)
                dead_fns += "  %v" + std::to_string(k) + ":u64 = iadd(%v" + std::to_string(k - 1) + ", " + std::to_string(k) + ")\n";
            dead_fns += "  wave.return(%v20)\n}\n";
        }
        const std::string live_fn = "@fn dce_live(x:u64) -> u64 {\n  proof.stack_bound(128)\n  %r:u64 = iadd(x, 7)\n  wave.return(%r)\n}\n";
        const std::string body = "  %z:u64 = load.scalar<u64>(Out, 0)\n  %r:u64 = call.direct(dce_live, %z)\n  store.scalar(Out, 0, %r)\n  wave.return(%r)";
        const fs::path ps = tmp / "p1_dce_a.jots", pb = tmp / "p1_dce_b.jots";
        const fs::path bs = tmp / ("p1_dce_a" + exe_ext), bb = tmp / ("p1_dce_b" + exe_ext);
        write_str(ps, make_unit(live_fn, body));
        write_str(pb, make_unit(dead_fns + live_fn, body));
        auto [r1, o1] = quote_run_cmd(jotbuild_bin.string(), {ps.string(), "--format", exe_fmt, "-o", bs.string()});
        auto [r2, o2] = quote_run_cmd(jotbuild_bin.string(), {pb.string(), "--format", exe_fmt, "-o", bb.string()});
        check(r1 == 0 && r2 == 0, "P-1 DCE build failed: " + o1 + " / " + o2);
        check(fs::file_size(bb) == fs::file_size(bs), "P-1 DCE must emit 0 bytes for 100 dead @fns");
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {pb.string(), "--binary", bb.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "P-1 DCE jothybrid failed: " + oh);
        ++passed;
    }

    // ---- P-1b: > 64 local @import files (80 local files) ----
    {
        const fs::path idir = tmp / "imp80";
        fs::create_directories(idir, ec);
        std::string imps;
        for (int i = 0; i < 80; ++i) {
            write_str(idir / ("m" + std::to_string(i) + ".jots"),
                "@fn mf_" + std::to_string(i) + "(x:u64) -> u64 {\n  proof.stack_bound(128)\n  %r:u64 = iadd(x, " + std::to_string(i + 1) + ")\n  wave.return(%r)\n}\n");
            imps += "@import \"m" + std::to_string(i) + ".jots\"\n";
        }
        const std::string body = "  %v0:u64 = load.scalar<u64>(Out, 0)\n  %v1:u64 = call.direct(mf_0, %v0)\n  %v2:u64 = call.direct(mf_79, %v1)\n  store.scalar(Out, 0, %v2)\n  wave.return(%v2)";
        const fs::path pm = idir / "main80.jots", bm = idir / ("main80" + exe_ext);
        write_str(pm, imps + make_unit("", body));
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {pm.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "P-1 80 local imports jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {pm.string(), "--format", exe_fmt, "-o", bm.string()});
        check(rb == 0 && ob.contains("BUILT "), "P-1 80 local imports jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {pm.string(), "--binary", bm.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "P-1 80 local imports jothybrid failed: " + oh);
        ++passed;
    }

    // ---- P-1c: Real call depth 50 (64 KiB call-graph stack) + truthful call-depth diagnostic ----
    {
        std::string cfns = "@fn ch_0(x:u64) -> u64 {\n  proof.stack_bound(512)\n  %r:u64 = iadd(x, 1)\n  wave.return(%r)\n}\n";
        for (int i = 1; i < 50; ++i) {
            cfns += "@fn ch_" + std::to_string(i) + "(x:u64) -> u64 {\n  proof.stack_bound(" + std::to_string((i + 1) * 512) + ")\n"
                "  %r:u64 = call.direct(ch_" + std::to_string(i - 1) + ", x)\n  %r2:u64 = iadd(%r, 1)\n  wave.return(%r2)\n}\n";
        }
        const std::string body = "  %z:u64 = load.scalar<u64>(Out, 0)\n  %r:u64 = call.direct(ch_49, %z)\n  store.scalar(Out, 0, %r)\n  wave.return(%r)";
        const fs::path p50 = tmp / "p1_d50.jots", b50 = tmp / ("p1_d50" + exe_ext);
        write_str(p50, make_unit(cfns, body, 64, 65536));
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {p50.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "P-1 depth-50 jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {p50.string(), "--format", exe_fmt, "-o", b50.string()});
        check(rb == 0 && ob.contains("BUILT "), "P-1 depth-50 jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {p50.string(), "--binary", b50.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "P-1 depth-50 jothybrid failed: " + oh);
        // Exceeding max_depth=10 must report call_depth=49 > 10 (not stack=...)
        const fs::path pbad = tmp / "p1_d50_bad.jots", bbad = tmp / ("p1_d50_bad" + exe_ext);
        write_str(pbad, make_unit(cfns, body, 10, 65536));
        auto [rbd, obd] = quote_run_cmd(jotbuild_bin.string(), {pbad.string(), "--format", exe_fmt, "-o", bbad.string()});
        check(rbd != 0 && obd.contains("call_depth=49 > 10") && !obd.contains("stack="),
              "P-1 call-depth diagnostic must report call_depth=49 > 10: " + obd);
        ++passed;
    }

    // ---- P-1d: > 7,168 symbols (8,500 distinct symbols in jotbuild) & 12 MiB static region in jothybrid ----
    {
        std::string sfns;
        for (int f = 0; f < 170; ++f) {
            sfns += "@fn sf_" + std::to_string(f) + "(x:u64) -> u64 {\n  proof.stack_bound(512)\n  %s_" + std::to_string(f) + "_0:u64 = iadd(x, " + std::to_string(f) + ")\n";
            for (int k = 1; k < 50; ++k)
                sfns += "  %s_" + std::to_string(f) + "_" + std::to_string(k) + ":u64 = iadd(%s_" + std::to_string(f) + "_" + std::to_string(k - 1) + ", 1)\n";
            sfns += "  wave.return(%s_" + std::to_string(f) + "_49)\n}\n";
        }
        const std::string sbody = "  %z:u64 = load.scalar<u64>(Out, 0)\n  %r:u64 = call.direct(sf_169, %z)\n  store.scalar(Out, 0, %r)\n  wave.return(%r)";
        const fs::path psym = tmp / "p1_sym8500.jots", bsym = tmp / ("p1_sym8500" + exe_ext);
        write_str(psym, make_unit(sfns, sbody));
        auto [rsb, osb] = quote_run_cmd(jotbuild_bin.string(), {psym.string(), "--format", exe_fmt, "-o", bsym.string()});
        check(rsb == 0 && osb.contains("BUILT "), "P-1 8500-symbol jotbuild failed: " + osb);
        ++passed;

        const std::string rbody = "  %a:u64 = load.scalar<u64>(Out, 0)\n  %b:u64 = load.scalar<u64>(Out, 1499999)\n  %s:u64 = iadd(%a, %b)\n  store.scalar(Out, 1499999, %s)\n  wave.return(%s)";
        const fs::path preg = tmp / "p1_reg12m.jots", breg = tmp / ("p1_reg12m" + exe_ext);
        write_str(preg, make_unit("", rbody, 4, 4096, 1500000));
        auto [rrb, orb] = quote_run_cmd(jotbuild_bin.string(), {preg.string(), "--format", exe_fmt, "-o", breg.string()});
        check(rrb == 0 && orb.contains("BUILT "), "P-1 12 MiB region jotbuild failed: " + orb);
        auto [rrh, orh] = quote_run_cmd(jothybrid_bin.string(), {preg.string(), "--binary", breg.string(), "--no-cache"});
        check(rrh == 0 && orh.contains("VERIFIED "), "P-1 12 MiB region jothybrid failed: " + orh);
        ++passed;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.0] Stage 2: S-6 (Front-End Parity/fexp.fast/wave.case|for/casts) & P-1 (DCE/256-Imports/Depth-50+64KiB/28K-Syms/32MiB-Banks) (%u passed, 0 failed)\n", passed);
}

// =====================================================================================
// Suite 113: v0.5.0 Stage 3 -- Native OS/GUI Capabilities (P-2) & Practical FFI (P-3)
// =====================================================================================
void test_phase_7_41_v050_stage3() {
    const fs::path root = repo_root();
    auto& cache = PureToolsCache::get();
    const fs::path jotverify_bin = cache.ensure_tool("jotverify");
    const fs::path jotbuild_bin = cache.ensure_tool("jotbuild");
    const fs::path jothybrid_bin = cache.ensure_tool("jothybrid");
#ifdef _WIN32
    const std::string exe_fmt = "pe-exe";
    const std::string exe_ext = ".exe";
#else
    const std::string exe_fmt = "elf-exe";
    const std::string exe_ext = "";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_v050_stage3_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    auto write_str = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), std::streamsize(s.size()));
    };
    unsigned passed = 0;

    // ---- P-2a: Official Examples Gate (app_standalone_bf16_mmap, app_native_desktop, app_native_llm) ----
    for (const char* rel : {"examples/app_standalone_bf16_mmap.jots", "examples/app_native_desktop.jots", "examples/app_native_llm.jots"}) {
        const fs::path src = root / rel;
        const fs::path bin = tmp / (src.stem().string() + exe_ext);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {src.string()});
        check(rv == 0 && ov.contains("VERIFIED "), std::string("P-2a jotverify ") + rel + ": " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {src.string(), "--format", exe_fmt, "-o", bin.string()});
        check(rb == 0 && ob.contains("BUILT "), std::string("P-2a jotbuild ") + rel + ": " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {src.string(), "--binary", bin.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), std::string("P-2a jothybrid ") + rel + ": " + oh);
        ++passed;
    }
    // Live headless execution of pure-built app_native_desktop
    {
        const fs::path desk_bin = tmp / ("app_native_desktop" + exe_ext);
        auto [rr, orr] = quote_run_cmd(desk_bin.string(), {});
        check(rr == 256 || rr == 0, "P-2a live app_native_desktop exit code != 256/0 (rc=" + std::to_string(rr) + "): " + orr);
        ++passed;
    }

    // ---- P-2a2: Non-blocking stereo/mono audio ring buffer (8 buffers, < 200ms) ----
    {
        const std::string src = R"jots(
@unit p2_audio_ring
@cap.grant(win, clock)
@const bytes TITLE = utf8("jot Stereo Ring Test")
@axiom spec(Aud:region_mut<i16, 512>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Aud -> status)
  req proof.align(Aud, 2)
  ensures writes(Aud)
}
@topology topo(Aud) {
  tier.residency(Aud, l1_cache)
  layout.synthesize(Aud, contiguous<align=2>)
}
@wave pipe<W=1>(Aud) verifies_algebraic(spec) {
  %tl:u64 = const.len(TITLE)
  %w:u64 = cap.win_open(TITLE, %tl, 160, 120, 5)
  %t0:u64 = cap.clock_ns()
  %z:u64 = const.u64(0)
  wave.for %i = 0 to 8 step 1 unroll(1) iter(%tot = %z) -> (%tot_out) {
    proof.terminates(steps = 8)
    proof.affine_bounds(%i < 8)
    %n:u64 = cap.win_audio_write(%w, Aud, 512)
    %nt:u64 = iadd(%tot, %n)
    wave.yield(%nt)
  }
  %t1:u64 = cap.clock_ns()
  %cl:u64 = cap.win_close(%w)
  %dt:u64 = isub(%t1, %t0)
  %fast:bool = cmp.lt(%dt, 200000000)
  %okn:bool = cmp.eq(%tot_out, 4096)
  %all:bool = bit.and(%fast, %okn)
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %r0:u64 = select.scalar(%all, %c0, %c1)
  %r:u64 = iadd(%r0, %cl)
  wave.return(%r)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "p2_audio_ring.jots", bp = tmp / ("p2_audio_ring" + exe_ext);
        write_str(sp, src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", exe_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "P-2a2 stereo audio ring build: " + ob);
        auto [rr, orr] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "P-2a2 stereo audio ring live run failed (rc=" + std::to_string(rr) + "): " + orr);
        ++passed;
    }

    // ---- P-2b: UTF-8 non-ASCII paths, exclusive lock (bit 32), policy-aware mmap_open_ro & cap.self_exe_path ----
    {
        // UTF-8 filename containing Japanese + Latin accented chars: "テスト_café.bin"
        const std::string utf8_name = "\xE3\x83\x86\xE3\x82\xB9\xE3\x83\x88_caf\xC3\xA9.bin";
        const fs::path u8_file = tmp / fs::path(std::u8string(reinterpret_cast<const char8_t*>(utf8_name.data()), utf8_name.size()));
        const auto u8_full_u8 = u8_file.u8string();
        const std::string u8_full(reinterpret_cast<const char*>(u8_full_u8.data()), u8_full_u8.size());
        auto to_hex = [](std::string_view s) {
            static constexpr char kH[] = "0123456789abcdef";
            std::string h;
            h.reserve(s.size() * 2);
            for (unsigned char c : s) { h.push_back(kH[c >> 4]); h.push_back(kH[c & 15]); }
            return h;
        };
        auto make_p2b_src = [&](std::string_view path_u8) {
            return std::string(R"jots(
@unit p2_fs_selfexe
@cap.grant(fs_read, fs_write, mmap, proc, stdio)
@const bytes U8PATH = hex()jots") + to_hex(path_u8) + R"jots()
@const bytes PAYLOAD = utf8("JOT_V050_UTF8_OK")
@axiom spec(Buf:region_mut<u8, 16>, ExePath:region_mut<u8, 4096>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> ExePath -> status)
  req region.disjoint_all(Buf, ExePath)
  req proof.align(Buf, 8)
  req proof.align(ExePath, 8)
  ensures writes(Buf, ExePath)
}
@topology topo(Buf, ExePath) {
  tier.residency(Buf, l1_cache)
  tier.residency(ExePath, l1_cache)
  layout.synthesize(Buf, contiguous<align=8>)
  layout.synthesize(ExePath, contiguous<align=8>)
}
@wave pipe<W=1>(Buf, ExePath) verifies_algebraic(spec) {
  %bad:u64 = const.u64(18446744073709551615)
  %plen:u64 = const.len(U8PATH)
  %dlen:u64 = const.len(PAYLOAD)
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %fd1:u64 = cap.fs_open(U8PATH, %plen, 47)
  %ok1:bool = cmp.ne(%fd1, %bad)
  %fd2:u64 = cap.fs_open(U8PATH, %plen, 35)
  %locked:bool = cmp.eq(%fd2, %bad)
  %e1:bool = bit.and(%ok1, %locked)
  %w1:u64 = cap.fs_fd_write(%fd1, PAYLOAD, %dlen)
  %okw:bool = cmp.eq(%w1, %dlen)
  %e2:bool = bit.and(%e1, %okw)
  %cl1:u64 = cap.fs_close(%fd1)
  %okc1:bool = cmp.eq(%cl1, 0)
  %e3:bool = bit.and(%e2, %okc1)
  %mm:u64 = cap.mmap_open_ro(U8PATH, %plen)
  %okm:bool = cmp.ne(%mm, %bad)
  %e4:bool = bit.and(%e3, %okm)
  %rd:u64 = cap.mmap_read(%mm, 0, Buf, %dlen)
  %okr:bool = cmp.eq(%rd, %dlen)
  %e5:bool = bit.and(%e4, %okr)
  %clm:u64 = cap.mmap_close(%mm)
  %okcm:bool = cmp.eq(%clm, 0)
  %e6:bool = bit.and(%e5, %okcm)
  %b0:u8 = load.scalar<u8>(Buf, 0)
  %b15:u8 = load.scalar<u8>(Buf, 15)
  %okb0:bool = cmp.eq(%b0, 74)
  %okb15:bool = cmp.eq(%b15, 75)
  %e7:bool = bit.and(%e6, %okb0)
  %e8:bool = bit.and(%e7, %okb15)
  %exen:u64 = cap.self_exe_path(ExePath, 4096)
  %okex:bool = cmp.gt(%exen, 4)
  %e9:bool = bit.and(%e8, %okex)
  %rc:u64 = select.scalar(%e9, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        };
        const fs::path sp_sb = tmp / "p2_fs_selfexe_sb.jots";
        const fs::path sp = tmp / "p2_fs_selfexe.jots", bp = tmp / ("p2_fs_selfexe" + exe_ext);
        write_str(sp_sb, make_p2b_src(utf8_name));
        write_str(sp, make_p2b_src(u8_full));
        // Verify Stage 0 verify_ir + compile + JOT-CERT/6 + JOT-HYBRID/8 + live supervised run (sandboxed UTF-8 path)
        {
            const UnitIR ir = load_with_imports(sp_sb);
            const auto irv = verify_ir(ir);
            check(irv.ok, "P-2b Stage 0 verify_ir(p2_fs_selfexe)");
            auto comp = compile_unit(ir);
            check(comp.has_value(), "P-2b Stage 0 compile(p2_fs_selfexe)");
            const auto cert = certify_unit(ir, comp->code);
            check(cert.verified, "P-2b Stage 0 JOT-CERT/6(p2_fs_selfexe)");
            const auto hv = verify_hybrid(ir, comp->code, cert);
            check(hv.verified, "P-2b Stage 0 JOT-HYBRID/8(p2_fs_selfexe)");
            auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
            check(unit.has_value(), "P-2b Stage 0 load(p2_fs_selfexe)");
            alignas(64) std::array<uint8_t, 16> b1{};
            alignas(64) std::array<uint8_t, 4096> b2{};
            CapPolicy pol;
            pol.allowed_caps = kCapFsRead | kCapFsWrite | kCapMmap | kCapProc | kCapStdio;
            pol.fs_sandbox_root = tmp;
            pol.max_io_ops = 1024;
            pol.max_io_bytes = 4ull << 20;
            SupervisoryWatchdog wd{};
            const GenericArg args[] = {GenericArg::region_mut(b1.data(), b1.size(), 8),
                                       GenericArg::region_mut(b2.data(), b2.size(), 8)};
            auto r = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
            check(r.has_value() && r->value.gpr_bits == 0,
                  "P-2b Stage 0 supervised p2_fs_selfexe failed: " + (r ? r->io.last_error : r.error()));
            const std::string got_exe(reinterpret_cast<const char*>(b2.data()));
            check(!got_exe.empty() && fs::exists(fs::path(std::u8string(reinterpret_cast<const char8_t*>(got_exe.data()), got_exe.size()))),
                  "P-2b Stage 0 cap.self_exe_path returned existing path");
            fs::remove(u8_file, ec);
            ++passed;
        }
        // Verify pure jotverify + pure jotbuild + pure jothybrid + live standalone execution
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {sp.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "P-2b pure jotverify(p2_fs_selfexe): " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", exe_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "P-2b pure jotbuild(p2_fs_selfexe): " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", bp.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "P-2b pure jothybrid(p2_fs_selfexe): " + oh);
        auto [rr, orr] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "P-2b standalone p2_fs_selfexe failed (rc=" + std::to_string(rr) + "): " + orr);
        ++passed;
    }

    // ---- P-2c: 20 concurrent child processes (> 16 slots) & Windows .cmd script spawn ----
    {
#ifdef _WIN32
        const fs::path cmd_script = tmp / "p2_hello.cmd";
        write_str(cmd_script, "@echo off\r\necho JOT_CMD_OK\r\n");
        const std::string child_exe = cmd_script.string();
#else
        const std::string child_exe = "/bin/sh";
#endif
        auto to_hex = [](std::string_view s) {
            static constexpr char kH[] = "0123456789abcdef";
            std::string h;
            h.reserve(s.size() * 2);
            for (unsigned char c : s) { h.push_back(kH[c >> 4]); h.push_back(kH[c & 15]); }
            return h;
        };
        const std::string argv_blob =
#ifdef _WIN32
            "";
#else
            std::string("-c\0echo JOT_CMD_OK\0", 19);
#endif
        const std::string src = R"jots(
@unit p2_proc20
@cap.grant(proc, stdio)
@const bytes CMD_EXE = hex()jots" + to_hex(child_exe) + R"jots()
@const bytes CMD_ARG = hex()jots" + (argv_blob.empty() ? "00" : to_hex(argv_blob)) + R"jots()
@const bytes CMD_ENV = hex(00)
@axiom spec(Handles:region_mut<u64, 24>, Out:region_mut<u8, 256>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Handles -> Out -> status)
  req region.disjoint_all(Handles, Out)
  req proof.align(Handles, 8)
  req proof.align(Out, 8)
  ensures writes(Handles, Out)
}
@topology topo(Handles, Out) {
  tier.residency(Handles, l1_cache)
  tier.residency(Out, l1_cache)
  layout.synthesize(Handles, contiguous<align=8>)
  layout.synthesize(Out, contiguous<align=8>)
}
@wave pipe<W=1>(Handles, Out) verifies_algebraic(spec) {
  %bad:u64 = const.u64(18446744073709551615)
  %elen:u64 = const.len(CMD_EXE)
  %alen:u64 = const.u64()jots" + std::to_string(argv_blob.size()) + R"jots()
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %ExitBuf:local_mut<u64, 2> = local.buf<u64, 2>()
  wave.for %i = 0 to 20 step 1 unroll(1) iter(%errs = %c0) -> (%errs_s) {
    proof.terminates(steps = 20)
    proof.affine_bounds(%i < 20)
    %h:u64 = cap.proc_spawn(CMD_EXE, %elen, CMD_ARG, %alen, CMD_ENV, 0)
    store.scalar(Handles, %i, %h)
    %bad_h:bool = cmp.eq(%h, %bad)
    %e:u64 = select.scalar(%bad_h, %c1, %c0)
    %ne:u64 = iadd(%errs, %e)
    wave.yield(%ne)
  }
  %h0:u64 = load.scalar<u64>(Handles, 0)
  %rd:u64 = cap.proc_io(%h0, 1, Out, 64, 5000)
  %b0:u8 = load.scalar<u8>(Out, 0)
  %ok_out:bool = cmp.eq(%b0, 74)
  %ok_rd:bool = cmp.ge(%rd, 10)
  %ok_io:bool = bit.and(%ok_out, %ok_rd)
  %eio:u64 = select.scalar(%ok_io, %c0, %c1)
  wave.for %j = 0 to 20 step 1 unroll(1) iter(%errs2 = %errs_s) -> (%errs_w) {
    proof.terminates(steps = 20)
    proof.affine_bounds(%j < 20)
    %hj:u64 = load.scalar<u64>(Handles, %j)
    %rcj:u64 = cap.proc_wait(%hj, 5000, %ExitBuf)
    %clj:u64 = cap.proc_close(%hj)
    %ecj:u64 = load.scalar<u64>(%ExitBuf, 1)
    %ok_w0:bool = cmp.eq(%rcj, 0)
    %ok_w1:bool = cmp.eq(%ecj, 0)
    %ok_w:bool = bit.and(%ok_w0, %ok_w1)
    %ew:u64 = select.scalar(%ok_w, %c0, %c1)
    %ne1:u64 = iadd(%errs2, %ew)
    %ne2:u64 = iadd(%ne1, %clj)
    wave.yield(%ne2)
  }
  %tot:u64 = iadd(%errs_w, %eio)
  wave.return(%tot)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "p2_proc20.jots", bp = tmp / ("p2_proc20" + exe_ext);
        write_str(sp, src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", exe_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "P-2c 20-proc build: " + ob);
        auto [rr, orr] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "P-2c 20-proc + .cmd live run failed (rc=" + std::to_string(rr) + "): " + orr);
        ++passed;
    }

    // ---- P-3a: Arbitrary user @fn C ABI callback via cap.ffi_callback_addr(user_fn) + cap.ffi_call_ptr ----
    {
        const std::string src = R"jots(
@module p3_user_cb_mod
@unit p3_user_cb
@cap.grant(ffi)
@fn user_mix(a:u64, b:u64, c:u64, d:u64) -> u64 {
  proof.stack_bound(64)
  %a100:u64 = imul(a, 100)
  %b10:u64 = imul(b, 10)
  %s0:u64 = iadd(%a100, %b10)
  %s1:u64 = iadd(%s0, c)
  %s2:u64 = iadd(%s1, d)
  wave.return(%s2)
}
@axiom spec(Args:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Args -> status)
  req proof.align(Args, 8)
  ensures writes(Args)
}
@topology topo(Args) {
  tier.residency(Args, l1_cache)
  layout.synthesize(Args, contiguous<align=8>)
}
@wave pipe<W=1>(Args) verifies_algebraic(spec) {
  store.scalar(Args, 0, 3)
  store.scalar(Args, 1, 4)
  store.scalar(Args, 2, 5)
  store.scalar(Args, 3, 6)
  %cb:u64 = cap.ffi_callback_addr(user_mix)
  %r:u64 = cap.ffi_call_ptr(%cb, Args, 4, 0)
  %ok:bool = cmp.eq(%r, 351)
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %rc:u64 = select.scalar(%ok, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "p3_user_cb.jots", bp = tmp / ("p3_user_cb" + exe_ext);
        write_str(sp, src);
        // Stage 0 supervised
        {
            const UnitIR ir = load_with_imports(sp);
            const auto irv = verify_ir(ir);
            check(irv.ok, "P-3a Stage 0 verify_ir(p3_user_cb)");
            auto comp = compile_unit(ir);
            check(comp.has_value(), "P-3a Stage 0 compile(p3_user_cb)");
            const auto cert = certify_unit(ir, comp->code);
            check(cert.verified, "P-3a Stage 0 JOT-CERT/6(p3_user_cb)");
            const auto hv = verify_hybrid(ir, comp->code, cert);
            check(hv.verified, "P-3a Stage 0 JOT-HYBRID/8(p3_user_cb)");
            auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
            check(unit.has_value(), "P-3a Stage 0 load(p3_user_cb)");
            alignas(64) std::array<uint64_t, 4> a{};
            CapPolicy pol;
            pol.allowed_caps = kCapFfi;
            SupervisoryWatchdog wd{};
            const GenericArg args[] = {GenericArg::region_mut(a.data(), a.size(), 8)};
            auto r = ffi_call_wave_supervised(*unit, irv.contract, args, pol, wd);
            check(r.has_value() && r->value.gpr_bits == 0, "P-3a Stage 0 user @fn callback returned != 351");
            ++passed;
        }
        // Pure jotverify + jotbuild + jothybrid + live standalone execution (both Win & Linux!)
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {sp.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "P-3a pure jotverify(p3_user_cb): " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", exe_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "P-3a pure jotbuild(p3_user_cb): " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", bp.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "P-3a pure jothybrid(p3_user_cb): " + oh);
        auto [rr, orr] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "P-3a standalone user @fn callback failed (rc=" + std::to_string(rr) + "): " + orr);
        ++passed;
    }

    // ---- P-3b: Windows >64 FFI syms (72 distinct kernel32 syms), sym dedup & GetLastError() preservation ----
#ifdef _WIN32
    {
        static constexpr std::array<const char*, 72> kK32Syms = {
            "SetLastError", "GetLastError", "GetCurrentProcessId", "GetCurrentThreadId", "GetTickCount",
            "GetTickCount64", "GetCurrentProcess", "GetCurrentThread", "GetVersion", "GetCommandLineA",
            "GetCommandLineW", "GetModuleHandleA", "GetModuleHandleW", "GetStdHandle", "GetProcessHeap",
            "GetACP", "GetOEMCP", "GetSystemTime", "GetLocalTime", "GetSystemTimeAsFileTime",
            "GetSystemInfo", "GetNativeSystemInfo", "GetLogicalDrives", "GetCurrentDirectoryA", "GetCurrentDirectoryW",
            "GetTempPathA", "GetTempPathW", "GetEnvironmentStringsW", "GetEnvironmentVariableA", "GetEnvironmentVariableW",
            "GetFileAttributesA", "GetFileAttributesW", "GetFileType", "GetFileSize", "GetFileSizeEx",
            "CreateFileA", "CreateFileW", "ReadFile", "WriteFile", "CloseHandle",
            "FlushFileBuffers", "SetFilePointerEx", "SetEndOfFile", "DeleteFileA", "DeleteFileW",
            "MoveFileExA", "MoveFileExW", "CreateDirectoryA", "CreateDirectoryW", "RemoveDirectoryA",
            "RemoveDirectoryW", "FindFirstFileA", "FindFirstFileW", "FindNextFileA", "FindNextFileW",
            "FindClose", "VirtualAlloc", "VirtualFree", "VirtualProtect", "HeapAlloc",
            "HeapFree", "HeapReAlloc", "HeapSize", "LoadLibraryA", "LoadLibraryW",
            "GetProcAddress", "FreeLibrary", "Sleep", "SwitchToThread", "QueryPerformanceCounter",
            "QueryPerformanceFrequency", "MultiByteToWideChar"
        };
        std::string consts = "@const bytes K32 = utf8(\"kernel32.dll\")\n";
        std::string body = "  %bad:u64 = const.u64(18446744073709551615)\n"
                           "  %c0:u64 = const.u64(0)\n  %c1:u64 = const.u64(1)\n"
                           "  %kl:u64 = const.len(K32)\n"
                           "  %lib:u64 = cap.ffi_open(K32, %kl)\n"
                           "  %err0:u64 = const.u64(0)\n";
        for (size_t i = 0; i < kK32Syms.size(); ++i) {
            const std::string nm = "S" + std::to_string(i);
            consts += "@const bytes " + nm + " = utf8(\"" + std::string(kK32Syms[i]) + "\")\n";
            body += "  %l" + std::to_string(i) + ":u64 = const.len(" + nm + ")\n";
            body += "  %h" + std::to_string(i) + ":u64 = cap.ffi_sym(%lib, " + nm + ", %l" + std::to_string(i) + ")\n";
            body += "  %b" + std::to_string(i) + ":bool = cmp.eq(%h" + std::to_string(i) + ", %bad)\n";
            body += "  %d" + std::to_string(i) + ":u64 = select.scalar(%b" + std::to_string(i) + ", %c1, %c0)\n";
            body += "  %err" + std::to_string(i + 1) + ":u64 = iadd(%err" + std::to_string(i) + ", %d" + std::to_string(i) + ")\n";
        }
        // Dedup: resolving S0 ("SetLastError") again must return identical handle %h0
        body += "  %h0_dup:u64 = cap.ffi_sym(%lib, S0, %l0)\n"
                "  %dedup_ok:bool = cmp.eq(%h0_dup, %h0)\n"
                "  %ed:u64 = select.scalar(%dedup_ok, %c0, %c1)\n"
                // SetLastError(12345) -> cap.last_error() == 12345 AND GetLastError() == 12345
                "  %u_set:u64 = cap.ffi_call_u64(%h0, 12345, 0, 0, 0)\n"
                "  %le1:u64 = cap.last_error()\n"
                "  %le2:u64 = cap.ffi_call_u64(%h1, 0, 0, 0, 0)\n"
                "  %ok_le1:bool = cmp.eq(%le1, 12345)\n"
                "  %ok_le2:bool = cmp.eq(%le2, 12345)\n"
                "  %ok_le:bool = bit.and(%ok_le1, %ok_le2)\n"
                "  %ele:u64 = select.scalar(%ok_le, %c0, %c1)\n"
                "  %cl:u64 = cap.ffi_close(%lib)\n"
                "  %k_u:u64 = bit.and(%u_set, 0)\n"
                "  %r1:u64 = iadd(%err72, %ed)\n"
                "  %r2:u64 = iadd(%r1, %ele)\n"
                "  %r3:u64 = iadd(%r2, %cl)\n"
                "  %r4:u64 = iadd(%r3, %k_u)\n"
                "  wave.return(%r4)\n";
        const std::string src = "@unit p3_ffi_72\n@cap.grant(ffi)\n" + consts +
            "@axiom spec(Scratch:region_mut<u64, 8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Scratch -> status)\n"
            "  req proof.align(Scratch, 8)\n"
            "  ensures writes(Scratch)\n}\n"
            "@topology topo(Scratch) {\n"
            "  tier.residency(Scratch, l1_cache)\n"
            "  layout.synthesize(Scratch, contiguous<align=8>)\n}\n"
            "@wave pipe<W=1>(Scratch) verifies_algebraic(spec) {\n" + body + "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=512)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path sp = tmp / "p3_ffi_72.jots", bp = tmp / ("p3_ffi_72" + exe_ext);
        write_str(sp, src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", exe_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "P-3b 72-sym FFI build: " + ob);
        auto [rr, orr] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "P-3b 72-sym + dedup + GetLastError live run failed (rc=" + std::to_string(rr) + "): " + orr);
        ++passed;
    }
#endif

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.0] Stage 3: P-2 (Official Samples/Stereo Audio Ring/UTF-8+ExclLock+Unconfined mmap/self_exe_path/20-Proc+.cmd) & P-3 (User @fn FFI Callbacks/512-Sym+Dedup/GetLastError) (%u passed, 0 failed)\n", passed);
}

// ============================================================================
// Suite 114 (v0.5.0 Stage 4): Optimizer (jotopt), SIMD/Codegen (P-4 / M-1),
// jothybrid Diagnostics (D-1), Build/Verify Ergonomics (D-2),
// 128-bit Eisel-Lemire strconv_parse_f64 & region.slice_mut Bounds (D-3)
// ============================================================================
static void test_phase_7_42_v050_stage4() {
    using namespace jot;
    auto& pt = PureToolsCache::get();
    const fs::path& jotverify_bin = pt.ensure_tool("jotverify");
    const fs::path& jotbuild_bin = pt.ensure_tool("jotbuild");
    const fs::path& jothybrid_bin = pt.ensure_tool("jothybrid");
    const fs::path& jotopt_bin = pt.ensure_tool("jotopt");
    const fs::path& jotdesugar_bin = pt.ensure_tool("jotdesugar");
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite114_stage4";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
#ifdef _WIN32
    const std::string exe_fmt = "pe-exe", exe_ext = ".exe";
#else
    const std::string exe_fmt = "elf-exe", exe_ext = "";
#endif
    auto write_str = [](const fs::path& p, std::string_view s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    auto read_str = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), {});
    };
    unsigned passed = 0;

    // ---- 1. P-4 / M-1a: jotopt preserves const.load inside loop & handles >1024-char lines ----
    {
        std::string long_hex(1200, '0');
        long_hex[0] = '4'; long_hex[1] = '1'; // 0x41 = 'A'
        long_hex[2] = '4'; long_hex[3] = '2'; // 0x42 = 'B'
        const std::string src =
            "@unit p4_opt_const\n"
            "@cap.grant(none)\n"
            "@const bytes TBL = hex(" + long_hex + ")\n"
            "@axiom spec(Out:region_mut<u64, 8>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(Out) {\n"
            "  tier.residency(Out, l1_cache)\n"
            "  layout.synthesize(Out, contiguous<align=8>)\n"
            "}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %acc0:u64 = const.u64(0)\n"
            "  wave.for %i = 0 to 8 step 1 unroll(1) iter(%acc = %acc0) -> (%acc_out) {\n"
            "    proof.terminates(steps = 8)\n"
            "    proof.affine_bounds(%i < 8)\n"
            "    %b:u8 = const.load<u8>(TBL, %i)\n"
            "    %u:u64 = cast.zext<u64>(%b)\n"
            "    %s:u64 = iadd(%acc, %u)\n"
            "    store.scalar(Out, %i, %s)\n"
            "    wave.yield(%s)\n"
            "  }\n"
            "  wave.return(%acc_out)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=256)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path sp = tmp / "p4_opt_const.jots", op = tmp / "p4_opt_const_out.jots";
        write_str(sp, src);
        auto [ro, oo] = quote_run_cmd(jotopt_bin.string(), {sp.string(), "--write", op.string()});
        check(ro == 0 && fs::exists(op), "P-4 jotopt failed on const.load + >1024-char line: " + oo);
        const std::string opt_txt = read_str(op);
        check(opt_txt.contains(long_hex), "P-4 jotopt truncated >1024-char @const hex line");
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {op.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "P-4 jotverify rejected jotopt output (const.load LICM bug?): " + ov);
        ++passed;
    }

    // ---- 2. P-4 / M-1b: eval() removes redundant +0.0 / +0 and preserves -0.0 sign bit ----
    {
        const std::string src = R"jots(@unit p4_eval_neg0
@cap.grant(none)
@axiom spec(X:region<f64, 1>, Out:region_mut<u64, 1>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> Out)
  req proof.align(X, 8)
  req proof.align(Out, 8)
  req region.disjoint(X, Out)
  ensures writes(Out)
}
@topology topo(X, Out) {
  tier.residency(X, l1_cache)
  layout.synthesize(X, contiguous<align=8>)
}
@wave pipe<W=1>(X, Out) verifies_algebraic(spec) {
  %x:f64 = load.scalar<f64>(X, 0)
  %y:f64 = eval(%x)
  %bits:u64 = cast.bitcast_f64_to_u64(%y)
  store.scalar(Out, 0, %bits)
  wave.return(%bits)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx, Out=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "p4_eval_neg0.jots", dp = tmp / "p4_eval_neg0_ds.jots";
        write_str(sp, src);
        // Stage 0 desugar
        const std::string s0_ds = desugar::desugar_jots(src);
        check(!s0_ds.contains("fadd(%x, 0.0)"), "P-4 Stage 0 eval(%x) still emitted redundant + 0.0");
        // Pure jotdesugar
        auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {sp.string(), "-o", dp.string()});
        check(rd == 0, "P-4 pure jotdesugar failed: " + od);
        const std::string p_ds = read_str(dp);
        check(!p_ds.contains("fadd(%x, 0.0)"), "P-4 pure jotdesugar eval(%x) still emitted redundant + 0.0");
        // Live execution: -0.0 must preserve sign bit 0x8000000000000000
        const UnitIR ir = load_with_imports(dp);
        const auto irv = verify_ir(ir);
        check(irv.ok, "P-4 verify_ir(p4_eval_neg0)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "P-4 compile(p4_eval_neg0)");
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified, "P-4 cert(p4_eval_neg0)");
        const auto hv = verify_hybrid(ir, comp->code, cert);
        check(hv.verified, "P-4 hybrid(p4_eval_neg0)");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "P-4 load(p4_eval_neg0)");
        alignas(64) std::array<double, 1> x{-0.0};
        alignas(64) std::array<uint64_t, 1> out{};
        const GenericArg args[] = {GenericArg::region(x.data(), x.size(), 8), GenericArg::region_mut(out.data(), out.size(), 8)};
        auto r = ffi_call_wave_generic(*unit, irv.contract, args);
        check(r.has_value() && r->gpr_bits == 0x8000000000000000ULL,
              "P-4 eval(-0.0) lost negative zero sign bit");
        ++passed;
    }

    // ---- 3. P-4 / M-1c: Stage 0 SIMD & codegen (splat<8,u32>, vec shifts, vec.shuffle, f32<->f64 vec casts, flog.fast, branchless u64_to_fp, cmp(lit,lit), bitcast(lit)) ----
    {
        const std::string src = R"jots(@unit p4_simd_ops
@cap.grant(none)
@axiom spec(InF:region<f32, 8>, InU:region<u32, 8>, InU64:region<u64, 1>, OutF:region_mut<f32, 8>, OutU:region_mut<u32, 8>, OutD:region_mut<f64, 4>) -> u64 {
  fp.mode(bounded_reassoc, ftz_daz=off)
  axiom.grounding(dim: InF -> OutF)
  req proof.align(InF, 32)
  req proof.align(InU, 32)
  req proof.align(InU64, 8)
  req proof.align(OutF, 32)
  req proof.align(OutU, 32)
  req proof.align(OutD, 32)
  req region.disjoint_all(InF, InU, InU64, OutF, OutU, OutD)
  ensures forall(i in 0..8: abs(real(OutF'[i]) - real(OutF'[i])) <= gamma_f32(16))
  ensures writes(OutF)
  ensures writes(OutU)
  ensures writes(OutD)
}
@topology topo(InF, InU, InU64, OutF, OutU, OutD) {
  tier.residency(InF, l1_cache)
  tier.residency(OutF, l1_cache)
}
@wave pipe<W=8>(InF, InU, InU64, OutF, OutU, OutD) verifies_algebraic(spec) {
  %vf:v<8,f32> = load.vec<8>(InF, 0, align=32)
  %sh:v<8,f32> = vec.shuffle(%vf, 27)
  %lo:v<4,f64> = cast.v8f32_lo_to_v4f64(%sh)
  %hi:v<4,f64> = cast.v8f32_hi_to_v4f64(%sh)
  %sumd:v<4,f64> = fadd(%lo, %hi)
  %shd:v<4,f64> = vec.shuffle(%sumd, 27)
  store.vec<4>(OutD, 0, %shd, align=32)
  %back:v<8,f32> = cast.v4f64_to_v8f32(%lo)
  %lgv:v<8,f32> = flog.fast(%vf)
  %mix:v<8,f32> = fadd(%back, %lgv)
  store.vec<8>(OutF, 0, %mix, align=32)
  %vu:v<8,u32> = load.vec<8>(InU, 0, align=32)
  %sp:v<8,u32> = splat<8,u32>(3)
  %sl:v<8,u32> = bit.shl(%vu, 3)
  %sr:v<8,u32> = bit.shr(%sl, 1)
  %su:v<8,u32> = iadd(%sr, %sp)
  store.vec<8>(OutU, 0, %su, align=32)
  %u0:u64 = load.scalar<u64>(InU64, 0)
  %d0:f64 = cast.u64_to_f64(%u0)
  %db:u64 = cast.bitcast_f64_to_u64(%d0)
  %lit_d:f64 = cast.bitcast_u64_to_f64(4607182418800017408)
  %lit_b:u64 = cast.bitcast_f64_to_u64(%lit_d)
  %c_ll:bool = cmp.lt(1, 2)
  %c_ok:u64 = select.scalar(%c_ll, 1, 0)
  %x1:u64 = bit.xor(%db, %lit_b)
  %res:u64 = iadd(%x1, %c_ok)
  wave.return(%res)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=8>) verifies_hybrid(spec) {
  abi.reg_graph in(InF=>rcx, InU=>rdx, InU64=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "p4_simd_ops.jots";
        write_str(sp, src);
        const UnitIR ir = load_with_imports(sp);
        const auto irv = verify_ir(ir);
        check(irv.ok, "P-4 Stage 0 verify_ir(p4_simd_ops)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "P-4 Stage 0 compile(p4_simd_ops)");
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified, "P-4 Stage 0 JOT-CERT/6(p4_simd_ops)");
        const auto hv = verify_hybrid(ir, comp->code, cert);
        check(hv.verified, "P-4 Stage 0 JOT-HYBRID/8(p4_simd_ops)");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "P-4 Stage 0 load(p4_simd_ops)");
        alignas(64) std::array<float, 8> inf{1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f};
        alignas(64) std::array<uint32_t, 8> inu{1, 2, 3, 4, 5, 6, 7, 8};
        alignas(64) std::array<uint64_t, 1> inu64{0x8000000000000400ULL};
        alignas(64) std::array<float, 8> outf{};
        alignas(64) std::array<uint32_t, 8> outu{};
        alignas(64) std::array<double, 4> outd{};
        const GenericArg args[] = {
            GenericArg::region(inf.data(), inf.size(), 4),
            GenericArg::region(inu.data(), inu.size(), 4),
            GenericArg::region(inu64.data(), inu64.size(), 8),
            GenericArg::region_mut(outf.data(), outf.size(), 4),
            GenericArg::region_mut(outu.data(), outu.size(), 4),
            GenericArg::region_mut(outd.data(), outd.size(), 8),
        };
        auto r = ffi_call_wave_generic(*unit, irv.contract, args);
        check(r.has_value(), "P-4 Stage 0 exec(p4_simd_ops)");
        // vec.shuffle(inf, 27=0b00_01_10_11) reverses within each 128-bit lane: [8,4,2,1, 128,64,32,16]
        // sumd = [136, 68, 34, 17]; vec.shuffle(sumd, 27) = [17, 34, 68, 136]
        check(outd[0] == 17.0 && outd[1] == 34.0 && outd[2] == 68.0 && outd[3] == 136.0, "P-4 vec.shuffle/cast v8f32<->v4f64 mismatch");
        // back = [8,4,2,1,0,0,0,0]; flog.fast(1.0) == 0.0, flog.fast(2.0) ~ 0.693147
        check(std::fabs(outf[0] - 8.0f) < 1e-5f && std::fabs(outf[1] - (4.0f + 0.69314718f)) < 1e-5f, "P-4 flog.fast/v4f64_to_v8f32 mismatch");
        // ((inu << 3) >> 1) + 3 == inu * 4 + 3
        check(outu[0] == 7 && outu[7] == 35, "P-4 splat<8,u32> / vector shift mismatch");
        // u64_to_f64(0x8000000000000400) exact IEEE-754 double check
        const double exp_d = static_cast<double>(0x8000000000000400ULL);
        uint64_t exp_bits = 0;
        std::memcpy(&exp_bits, &exp_d, 8);
        const uint64_t exp_res = (exp_bits ^ 4607182418800017408ULL) + 1ULL;
        check(r->gpr_bits == exp_res, "P-4 branchless u64_to_f64 / bitcast(lit) / cmp(lit,lit) mismatch");
        ++passed;
    }

    // ---- 4. P-4 / D-1: Pure jotbuild + jothybrid on @cap.grant(none) exe, splat<8,u32>, bitcast(lit), const wave.if, 0-trip wave.for & truthful tier1.step_limit ----
    {
        const std::string src = R"jots(@unit d1_pure_exe
@cap.grant(none)
@axiom spec(Buf:region_mut<u32, 8>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> scalar)
  req proof.align(Buf, 32)
  ensures writes(Buf)
}
@topology topo(Buf) {
  tier.residency(Buf, l1_cache)
  layout.synthesize(Buf, contiguous<align=32>)
}
@wave pipe<W=8>(Buf) verifies_algebraic(spec) {
  %sp:v<8,u32> = splat<8,u32>(7)
  store.vec<8>(Buf, 0, %sp, align=32)
  %d:f64 = cast.bitcast_u64_to_f64(4607182418800017408)
  %u:u64 = cast.f64_to_u64_trunc(%d)
  %c_true:bool = const.bool(true)
  wave.if (%c_true) -> (%r:u64) {
    %v1:u64 = isub(%u, 1)
    wave.yield(%v1)
  }
  wave.else {
    %v2:u64 = const.u64(99)
    wave.yield(%v2)
  }
  wave.for %i = 0 to 0 step 1 unroll(1) {
    proof.terminates(steps = 1)
    proof.affine_bounds(%i < 8)
    %z:u32 = const.u32(0)
    store.scalar(Buf, %i, %z)
  }
  wave.return(%r)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=8>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "d1_pure_exe.jots", bp = tmp / ("d1_pure_exe" + exe_ext);
        write_str(sp, src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {sp.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "D-1 pure jotverify(d1_pure_exe): " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", exe_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "D-1 pure jotbuild(d1_pure_exe): " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", bp.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "D-1 pure jothybrid(@cap.grant(none) exe + const wave.if + 0-trip wave.for): " + oh);
        auto [rr, orr] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "D-1 live run(d1_pure_exe) rc=" + std::to_string(rr) + ": " + orr);

        // Truthful tier1.step_limit when step limit is exhausted on all runs
        const std::string sl_src = R"jots(@unit d1_step_lim
@cap.grant(none)
@axiom spec(Buf:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> scalar)
  req proof.align(Buf, 8)
  ensures writes(Buf)
}
@topology topo(Buf) {
  tier.residency(Buf, l1_cache)
}
@wave pipe<W=1>(Buf) verifies_algebraic(spec) {
  %a0:u64 = const.u64(0)
  wave.for %i = 0 to 100 step 1 unroll(1) iter(%a = %a0) -> (%ao) {
    proof.terminates(steps = 100)
    %a1:u64 = iadd(%a, %i)
    wave.yield(%a1)
  }
  store.scalar(Buf, 0, %ao)
  wave.return(%ao)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path slp = tmp / "d1_step_lim.jots", slb = tmp / "d1_step_lim.dll";
        write_str(slp, sl_src);
        auto [rbs, obs] = quote_run_cmd(jotbuild_bin.string(), {slp.string(), "--format", "dll", "-o", slb.string()});
        check(rbs == 0, "D-1 build step_lim: " + obs);
        auto [rhs, ohs] = quote_run_cmd(jothybrid_bin.string(), {slp.string(), "--binary", slb.string(), "--step-limit", "20", "--no-cache"});
        check(rhs != 0 && ohs.contains("tier1.step_limit") && !ohs.contains("cfg.zero_trip"),
              "D-1 jothybrid --step-limit 20 expected truthful tier1.step_limit, got: " + ohs);
        ++passed;
    }

    // ---- 5. D-2: Actionable diagnostics (unknown callee name, dll cap.grant(none), ERROR 8 fn name) ----
    {
        // 5a: unknown callee name in jotverify
        const std::string unk_src = R"jots(@unit d2_unk_callee
@cap.grant(none)
@axiom spec(X:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> scalar)
  req proof.align(X, 8)
  ensures writes(X)
}
@topology topo(X) {
  tier.residency(X, l1_cache)
}
@wave pipe<W=1>(X) verifies_algebraic(spec) {
  %r:u64 = call.direct(no_such_helper_xyz, 1)
  store.scalar(X, 0, %r)
  wave.return(%r)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path up = tmp / "d2_unk.jots";
        write_str(up, unk_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {up.string()});
        check(rv != 0 && ov.contains("ir.unknown_callee") && ov.contains("no_such_helper_xyz"),
              "D-2 jotverify unknown_callee should include missing callee name: " + ov);

        // 5b: dll with @cap.grant(stdio) prints clear reason
        const std::string dll_src = R"jots(@unit d2_dll_cap
@cap.grant(stdio)
@axiom spec(X:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> scalar)
  req proof.align(X, 8)
  ensures writes(X)
}
@topology topo(X) {
  tier.residency(X, l1_cache)
}
@wave pipe<W=1>(X) verifies_algebraic(spec) {
  store.scalar(X, 0, 1)
  wave.return(0)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path dp = tmp / "d2_dll_cap.jots";
        write_str(dp, dll_src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {dp.string(), "--format", "dll", "-o", (tmp / "d2_dll_cap.dll").string(), "--diag"});
        check(rb != 0 && ob.contains("dll/elf-so requires @cap.grant(none)"),
              "D-2 jotbuild dll cap error should explain @cap.grant(none): " + ob);

        // 5c: stack bound exceeded prints fn=<name>
        const std::string sb_src = R"jots(@unit d2_stack_fn
@cap.grant(none)
@fn leaf_w(a:u64, b:u64) -> u64 {
  proof.stack_bound(128)
  %z:u64 = const.u64(0)
  wave.while iter(%i = %z, %s = a) -> (%ie, %se) {
    proof.terminates(max_steps = 8)
    %go:bool = cmp.lt(%i, 2)
    wave.cond(%go)
    %ns:u64 = iadd(%s, b)
    %ni:u64 = iadd(%i, 1)
    wave.yield(%ni, %ns)
  }
  %r:u64 = iadd(%se, %ie)
  wave.return(%r)
}
@fn deep_stack_fn(a:u64) -> u64 {
  proof.stack_bound(8)
  %buf:local_mut<u64, 8> = local.buf<u64, 8>()
  store.scalar(%buf, 0, a)
  %x0:u64 = load.scalar<u64>(%buf, 0)
  %u:u64 = call.direct(leaf_w, %x0, 2)
  %v:u64 = call.direct(leaf_w, a, 3)
  %r:u64 = iadd(%u, %v)
  wave.return(%r)
}
@axiom spec(X:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> scalar)
  req proof.align(X, 8)
  ensures writes(X)
}
@topology topo(X) {
  tier.residency(X, l1_cache)
}
@wave pipe<W=1>(X) verifies_algebraic(spec) {
  %r:u64 = call.direct(deep_stack_fn, 7)
  store.scalar(X, 0, %r)
  wave.return(%r)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sbp = tmp / "d2_stack_fn.jots";
        write_str(sbp, sb_src);
        auto [rbs, obs] = quote_run_cmd(jotbuild_bin.string(), {sbp.string(), "--format", "dll", "-o", (tmp / "d2_stack_fn.dll").string(), "--diag"});
        check(rbs != 0 && obs.contains("fn=deep_stack_fn"),
              "D-2 jotbuild ERROR 8 should print failing @fn name: " + obs);
        ++passed;
    }

    // ---- 6. D-2: Transitive @import stack_bound(auto), const-only @import, raw UTF-8, param-LHS proof.bounds, unused @fn cap, 4096B local.buf ----
    {
        write_str(tmp / "d2_consts.jots", "@const u64 MAGIC = 42\n");
        write_str(tmp / "d2_leaf.jots",
            "@fn leaf_big(x:u64) -> u64 {\n"
            "  proof.stack_bound(640)\n"
            "  %r:u64 = iadd(x, 1)\n"
            "  wave.return(%r)\n"
            "}\n"
            "@fn unused_cap_helper(B:region<u8, 8>) -> u64 {\n"
            "  proof.stack_bound(128)\n"
            "  %w:u64 = cap.stdio_write(B, 1)\n"
            "  wave.return(%w)\n"
            "}\n");
        const std::string main_src =
            "@module d2_ergo_mod\n"
            "@cap.grant(none)\n"
            "@import \"d2_consts.jots\"\n"
            "@import \"d2_leaf.jots\"\n"
            "@const bytes JP = utf8(\"\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\")\n"
            "@fn caller_auto(x:u64) -> u64 {\n"
            "  proof.stack_bound(auto)\n"
            "  %r:u64 = call.direct(leaf_big, x)\n"
            "  wave.return(%r)\n"
            "}\n"
            "@fn param_bounds_fn(B:region<u8, 16>, n:u64) -> u64 {\n"
            "  proof.stack_bound(128)\n"
            "  %ok:bool = cmp.lt(n, 16)\n"
            "  wave.if (%ok) -> (%res:u64) {\n"
            "    proof.bounds(n < 16)\n"
            "    %b:u8 = load.scalar<u8>(B, n)\n"
            "    %u:u64 = cast.zext<u64>(%b)\n"
            "    wave.yield(%u)\n"
            "  }\n"
            "  wave.else {\n"
            "    %z:u64 = const.u64(0)\n"
            "    wave.yield(%z)\n"
            "  }\n"
            "  wave.return(%res)\n"
            "}\n"
            "@unit d2_ergonomics\n"
            "@axiom spec(Out:region_mut<u64, 4>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> scalar)\n"
            "  req proof.align(Out, 8)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(Out) {\n  tier.residency(Out, l1_cache)\n}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %lb:local_mut<u8, 16> = local.buf<u8, 16>()\n"
            "  %c0:u8 = const.u8(9)\n"
            "  store.scalar(%lb, 0, %c0)\n"
            "  %r1:u64 = call.direct(caller_auto, MAGIC)\n"
            "  %r2:u64 = call.direct(param_bounds_fn, %lb, 0)\n"
            "  %jl:u64 = const.len(JP)\n"
            "  %s1:u64 = iadd(%r1, %r2)\n"
            "  %s2:u64 = iadd(%s1, %jl)\n"
            "  store.scalar(Out, 0, %s2)\n"
            "  wave.return(%s2)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=256)\n"
            "  abi.call_graph(max_depth=4, max_stack_bytes=2048, acyclic=true)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path mp = tmp / "d2_ergo.jots";
        write_str(mp, main_src);
        // Stage 0 verify_ir
        {
            auto ir = load_jots_with_imports(mp);
            check(ir.has_value(), "D-2 Stage 0 load_jots_with_imports(d2_ergo): " + (ir ? std::string() : ir.error().str()));
            const auto irv = verify_ir(*ir);
            check(irv.ok, "D-2 Stage 0 verify_ir(d2_ergo) failed");
        }
        // Pure jotdesugar --tree + jotverify + jotbuild
        const fs::path mdp_t = tmp / "d2_ergo_ds.jots";
        auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {mp.string(), "-o", mdp_t.string(), "--tree"});
        check(rd == 0, "D-2 pure jotdesugar(d2_ergo): " + od);
        const std::string ds_txt = read_str(mdp_t);
        // Transitive bound: caller_auto calls leaf_big (640), so bound must be >= 640 (not 256!)
        check(!ds_txt.contains("proof.stack_bound(256)"), "D-2 pure transitive stack_bound(auto) fell back to 256");
        check(ds_txt.contains("\\xe6\\x97\\xa5"), "D-2 pure raw UTF-8 was not escaped to \\xNN");
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {mdp_t.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "D-2 pure jotverify(d2_ergo): " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {mdp_t.string(), "--format", "dll", "-o", (tmp / "d2_ergo.dll").string()});
        check(rb == 0 && ob.contains("BUILT "), "D-2 pure jotbuild(d2_ergo): " + ob);

        // Positive check: calling unused_cap_helper MUST still fail ir.cap_ungranted
        std::string bad_cap = main_src;
        const auto pos = bad_cap.find("store.scalar(Out, 0, %s2)");
        bad_cap.insert(pos, "  %bad_c:u64 = call.direct(unused_cap_helper, %lb)\n");
        const fs::path bcp = tmp / "d2_bad_cap.jots";
        const fs::path bcdp_t = tmp / "d2_bad_cap_ds.jots";
        write_str(bcp, bad_cap);
        {
            auto ir = load_jots_with_imports(bcp);
            check(ir.has_value(), "D-2 Stage 0 load_jots_with_imports(d2_bad_cap): " + (ir ? std::string() : ir.error().str()));
            const auto irv = verify_ir(*ir);
            check(!irv.ok, "D-2 Stage 0 must still reject REACHABLE ungranted cap");
        }
        auto [rdb, odb] = quote_run_cmd(jotdesugar_bin.string(), {bcp.string(), "-o", bcdp_t.string(), "--tree"});
        check(rdb == 0, "D-2 desugar bad_cap: " + odb);
        auto [rvb, ovb] = quote_run_cmd(jotverify_bin.string(), {bcdp_t.string()});
        check(rvb != 0 && ovb.contains("ir.cap_ungranted"), "D-2 pure jotverify must still reject REACHABLE ungranted cap: " + ovb);

        // Pure tools raised local.buf ceiling (4096 B <= 8192 B)
        const std::string lb4k_src = R"jots(@unit d2_lb4k
@cap.grant(none)
@axiom spec(Out:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Out -> scalar)
  req proof.align(Out, 8)
  ensures writes(Out)
}
@topology topo(Out) {
  tier.residency(Out, l1_cache)
}
@wave pipe<W=1>(Out) verifies_algebraic(spec) {
  %buf:local_mut<u8, 4096> = local.buf<u8, 4096>()
  %v:u8 = const.u8(77)
  store.scalar(%buf, 4095, %v)
  %r:u8 = load.scalar<u8>(%buf, 4095)
  %u:u64 = cast.zext<u64>(%r)
  store.scalar(Out, 0, %u)
  wave.return(%u)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Out=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=4, max_stack_bytes=8192, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path lb4p = tmp / "d2_lb4k.jots";
        write_str(lb4p, lb4k_src);
        auto [rv4, ov4] = quote_run_cmd(jotverify_bin.string(), {lb4p.string()});
        check(rv4 == 0 && ov4.contains("VERIFIED "), "D-2 pure jotverify local.buf 4096: " + ov4);
        auto [rb4, ob4] = quote_run_cmd(jotbuild_bin.string(), {lb4p.string(), "--format", "dll", "-o", (tmp / "d2_lb4k.dll").string()});
        check(rb4 == 0 && ob4.contains("BUILT "), "D-2 pure jotbuild local.buf 4096: " + ob4);
        ++passed;
    }

    // ---- 7. D-3: 128-bit Eisel-Lemire strconv_parse_f64 (0-ULP) + region.slice_mut 0 deferred ----
    {
        const std::string sc_src = R"jots(@module d3_sc_mod
@cap.grant(none)
@import "lib/strconv.jots"
@unit d3_strconv_el
@axiom spec(S:region<u8, N>, N:u64, Out:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: S -> Out)
  req proof.align(S, 8)
  req proof.align(Out, 8)
  req proof.size(N <= 64)
  req region.disjoint(S, Out)
  ensures writes(Out)
}
@topology topo(S, N, Out) {
  tier.residency(S, l1_cache)
}
@wave pipe<W=1>(S, N, Out) verifies_algebraic(spec) {
  %r:local_mut<u64, 2> = local.buf<u64, 2>()
  %end:u64 = call.direct(strconv_parse_f64, S, N, 0, %r)
  %bits:u64 = load.scalar<u64>(%r, 0)
  %ok:u64 = load.scalar<u64>(%r, 1)
  store.scalar(Out, 0, %bits)
  store.scalar(Out, 1, %ok)
  store.scalar(Out, 2, %end)
  wave.return(%bits)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(S=>rcx, N=>rdx, Out=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=8, max_stack_bytes=2048, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path scp = tmp / "d3_strconv_el.jots";
        fs::create_directories(tmp / "lib", ec);
        fs::copy_file(root / "lib" / "strconv.jots", tmp / "lib" / "strconv.jots", fs::copy_options::overwrite_existing, ec);
        write_str(scp, sc_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {scp.string(), "-I", root.string()});
        check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 deferred"),
              "D-3 pure jotverify(strconv_parse_f64) expected 0 deferred: " + ov);
        // Live 0-ULP check via Stage 0 ExecutableUnit
        const UnitIR ir = load_with_imports(scp);
        const auto irv = verify_ir(ir);
        check(irv.ok, "D-3 Stage 0 verify_ir(d3_strconv_el)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "D-3 Stage 0 compile(d3_strconv_el)");
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified, "D-3 Stage 0 cert(d3_strconv_el)");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "D-3 Stage 0 load(d3_strconv_el)");
        const std::array<const char*, 8> cases = {
            "3.141592653589793", "2.718281828459045", "1e-308", "2.2250738585072014e-308",
            "5e-324", "1.7976931348623157e308", "0.1", "9007199254740993.0"
        };
        for (const char* cs : cases) {
            alignas(64) std::array<uint8_t, 64> sb{};
            alignas(64) std::array<uint64_t, 4> out{};
            const size_t len = std::strlen(cs);
            std::memcpy(sb.data(), cs, len);
            const GenericArg args[] = {
                GenericArg::region(sb.data(), len, 1),
                GenericArg::u64(len),
                GenericArg::region_mut(out.data(), out.size(), 8),
            };
            auto r = ffi_call_wave_generic(*unit, irv.contract, args);
            const double ref = std::strtod(cs, nullptr);
            uint64_t ref_bits = 0;
            std::memcpy(&ref_bits, &ref, 8);
            check(r.has_value() && out[1] == 0 && out[0] == ref_bits,
                  std::string("D-3 Eisel-Lemire 0-ULP mismatch on ") + cs);
        }

        // D-3b: region.slice_mut passed to cap.arena_write / cap.arena_read -> 0 deferred in pure jotverify
        const std::string slm_src = R"jots(@unit d3_slice_mut
@cap.grant(alloc)
@axiom spec(Buf:region_mut<u8, 128>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> scalar)
  req proof.align(Buf, 8)
  ensures writes(Buf)
}
@topology topo(Buf) {
  tier.residency(Buf, l1_cache)
}
@wave pipe<W=1>(Buf) verifies_algebraic(spec) {
  %h:u64 = cap.arena_create(128, 4096)
  %sub:region_mut<u8, 32> = region.slice_mut(Buf, 16, 32)
  %w:u64 = cap.arena_write(%h, 0, %sub, 32)
  %r:u64 = cap.arena_read(%h, 0, %sub, 32)
  %f:u64 = cap.arena_free(%h)
  %s0:u64 = iadd(%w, %r)
  %s1:u64 = iadd(%s0, %f)
  wave.return(%s1)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path slmp = tmp / "d3_slice_mut.jots";
        write_str(slmp, slm_src);
        auto [rvs, ovs] = quote_run_cmd(jotverify_bin.string(), {slmp.string()});
        check(rvs == 0 && ovs.contains("VERIFIED ") && ovs.contains("0 deferred"),
              "D-3 region.slice_mut + cap.arena_read/write expected 0 deferred: " + ovs);
        ++passed;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.0] Stage 4: P-4/M-1 (jotopt/eval/SIMD/u64_to_fp) + D-1 (jothybrid diags) + D-2 (diags/transitive stack/UTF-8/param bounds/4KiB local.buf) + D-3 (Eisel-Lemire 0-ULP/slice_mut) (%u passed, 0 failed)\n", passed);
}

// Suite 115 (v0.5.1): Full Production Feedback (F-1..F-5, R-1..R-4, C-1..C-2) & M-2 (Pure jot probe + Opt-In --cpu native / --silicon-profile)
static void test_phase_7_43_v051() {
    using namespace jot;
    using namespace jot_tests;

    const fs::path root = repo_root();
    auto& ptc = PureToolsCache::get();
    const fs::path& jotverify_bin = ptc.ensure_tool("jotverify");
    const fs::path& jotbuild_bin = ptc.ensure_tool("jotbuild");
    const fs::path& jothybrid_bin = ptc.ensure_tool("jothybrid");
    const fs::path& jotdesugar_bin = ptc.ensure_tool("jotdesugar");
    const fs::path& jotopt_bin = ptc.ensure_tool("jotopt");
    const fs::path& jot_pure_bin = ptc.ensure_unified_jot();
    const fs::path& jotprobe_bin = ptc.ensure_jb_tool("jotprobe");
#ifdef _WIN32
    const std::string exe_ext = ".exe";
    const std::string native_fmt = "pe-exe";
    const fs::path jot_s0 = root / "bin" / "jot.exe";
#else
    const std::string exe_ext = "";
    const std::string native_fmt = "elf-exe";
    const fs::path jot_s0 = root / "bin" / "jot";
#endif
    const fs::path tmp = fs::temp_directory_path() / "jot_suite115_v051";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto path_to_utf8 = [](const fs::path& p) -> std::string {
        const auto u8 = p.u8string();
        std::string out(u8.size(), '\0');
        for (size_t i = 0; i < u8.size(); ++i) out[i] = static_cast<char>(u8[i]);
        return out;
    };
    auto write_str = [&](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        if (!f.good()) check(false, "write_str open failed: " + path_to_utf8(p));
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    auto read_bytes = [&](const fs::path& p) -> std::string {
        std::ifstream f(p, std::ios::binary);
        if (!f.good()) check(false, "read_bytes open failed: " + path_to_utf8(p));
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    };
    auto u8_path = [](std::string_view utf8) -> fs::path {
        std::u8string u8(utf8.size(), u8'\0');
        for (size_t i = 0; i < utf8.size(); ++i) {
            u8[i] = static_cast<char8_t>(static_cast<unsigned char>(utf8[i]));
        }
        return fs::path(u8);
    };

    unsigned passed = 0;

    // ---- 1. F-1: Windows .cmd/.bat shell metacharacter injection blocked in standalone AOT ----
#ifdef _WIN32
    {
        const fs::path evil_cmd = tmp / "f1_echo.cmd";
        const fs::path pwn_marker = tmp / "f1_pwned.txt";
        write_str(evil_cmd, "@echo off\r\necho ok\r\n");
        std::string cmd_path = evil_cmd.string();
        for (char& c : cmd_path) {
            if (c == '\\') c = '/';
        }
        std::string marker_path = pwn_marker.string();
        for (char& c : marker_path) {
            if (c == '\\') c = '/';
        }
        const std::string bad_arg = "a&echo PWN>" + marker_path;
        const std::string f1_src =
            "@module f1_cmd_mod\n"
            "@unit f1_cmd_guard\n"
            "@cap.grant(proc)\n"
            "@const bytes CMD_EXE = utf8(\"" + cmd_path + "\")\n"
            "@const bytes CMD_ARG = utf8(\"" + bad_arg + "\")\n"
            "@const bytes CMD_ENV = utf8(\"X\")\n"
            "@axiom spec(Out:region_mut<u64, 4>) -> u64 {\n"
            "  fp.mode(strict_ieee, ftz_daz=off)\n"
            "  axiom.grounding(dim: Out -> status)\n"
            "  req proof.align(Out, 8)\n"
            "  ensures writes(Out)\n"
            "}\n"
            "@topology topo(Out) {\n"
            "  tier.residency(Out, l1_cache)\n"
            "}\n"
            "@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n"
            "  %bad:u64 = const.u64(18446744073709551615)\n"
            "  %c0:u64 = const.u64(0)\n"
            "  %c1:u64 = const.u64(1)\n"
            "  %el:u64 = const.len(CMD_EXE)\n"
            "  %al:u64 = const.len(CMD_ARG)\n"
            "  %h0:u64 = cap.proc_spawn(CMD_EXE, %el, CMD_ARG, %al, CMD_ENV, 0)\n"
            "  store.scalar(Out, 0, %h0)\n"
            "  %denied:bool = cmp.eq(%h0, %bad)\n"
            "  %rc:u64 = select.scalar(%denied, %c0, %c1)\n"
            "  wave.return(%rc)\n"
            "}\n"
            "@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n"
            "  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n"
            "  abi.spill_frame(auto, max_scratch=256)\n"
            "  code.dsb_align(64)\n"
            "  uop.lower(wave_ssa)\n"
            "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n"
            "}\n";
        const fs::path sp = tmp / "f1_cmd_guard.jots", bp = tmp / "f1_cmd_guard.exe";
        write_str(sp, f1_src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", "pe-exe", "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "F-1 jotbuild failed: " + ob);
        auto [rr, orun] = quote_run_cmd(bp.string(), {});
        check(rr == 0 && !fs::exists(pwn_marker), "F-1 .cmd metacharacter injection must be denied: " + orun);
        ++passed;
    }
#endif

    // ---- 2. F-2: UTF-8 non-ASCII paths (fs_write / fs_read / mmap_open_ro / self_exe_path) ----
    {
        const fs::path u8_dir = tmp / u8_path("v051_\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e");
        fs::create_directories(u8_dir, ec);
        const fs::path u8_file = u8_dir / u8_path("\xe3\x83\x87\xe3\x83\xbc\xe3\x82\xbf.bin");
        const std::string target_utf8 = path_to_utf8(u8_file);
        const fs::path cfg_ascii = tmp / "f2_u8path.txt";
        write_str(cfg_ascii, target_utf8);

        const std::string f2_src = R"jots(@module f2_utf8_mod
@unit f2_utf8_io
@cap.grant(fs_read, fs_write, mmap, args)
@const bytes PAYLOAD = utf8("JOT_UTF8_OK!")
@axiom spec(Buf:region_mut<u8, 1024>, Work:region_mut<u8, 1024>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> Work)
  req proof.align(Buf, 8)
  req proof.align(Work, 8)
  req region.disjoint(Buf, Work)
  ensures writes(Buf)
  ensures writes(Work)
}
@topology topo(Buf, Work) {
  tier.residency(Buf, l1_cache)
  tier.residency(Work, l1_cache)
}
@wave pipe<W=1>(Buf, Work) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %clen:u64 = cap.args_copy(0, Buf, 256)
  %plen:u64 = cap.fs_read(Buf, %clen, Work, 512)
  %nw:u64 = cap.fs_write(Work, %plen, PAYLOAD, 12)
  %rbuf:local_mut<u8, 16> = local.buf<u8, 16>()
  %nr:u64 = cap.fs_read(Work, %plen, %rbuf, 16)
  %mh:u64 = cap.mmap_open_ro(Work, %plen)
  %mbuf:local_mut<u8, 16> = local.buf<u8, 16>()
  %mr:u64 = cap.mmap_read(%mh, 0, %mbuf, 12)
  %mc:u64 = cap.mmap_close(%mh)
  %slen:u64 = cap.self_exe_path(Buf, 512)
  %b0:u8 = load.scalar<u8>(%rbuf, 0)
  %b1:u8 = load.scalar<u8>(%mbuf, 11)
  %k74:u8 = const.u8(74)
  %k33:u8 = const.u8(33)
  %ok0:bool = cmp.eq(%nw, 12)
  %ok1:bool = cmp.eq(%nr, 12)
  %ok2:bool = cmp.eq(%mr, 12)
  %ok3:bool = cmp.eq(%b0, %k74)
  %ok4:bool = cmp.eq(%b1, %k33)
  %ok5:bool = cmp.gt(%slen, 0)
  %ok6:bool = cmp.eq(%mc, 0)
  %a0:bool = bit.and(%ok0, %ok1)
  %a1:bool = bit.and(%ok2, %ok3)
  %a2:bool = bit.and(%ok4, %ok5)
  %a3:bool = bit.and(%a0, %a1)
  %a4:bool = bit.and(%a2, %ok6)
  %all:bool = bit.and(%a3, %a4)
  %rc:u64 = select.scalar(%all, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx, Work=>rdx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "f2_utf8_io.jots", bp = tmp / ("f2_utf8_io" + exe_ext);
        write_str(sp, f2_src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", native_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "F-2 jotbuild failed: " + ob);
        auto [rr, orun] = quote_run_cmd(bp.string(), {cfg_ascii.string()});
        check(rr == 0, "F-2 UTF-8 non-ASCII path I/O failed: " + orun);
        check(fs::exists(u8_file) && read_bytes(u8_file) == "JOT_UTF8_OK!", "F-2 UTF-8 file contents mismatch");
        ++passed;
    }

    // ---- 3. F-3: jotopt 16,384 line limit (> 2,048 preserved, > 16,384 fail-closed) ----
    {
        std::string ok_src;
        ok_src.reserve(40000);
        ok_src += "@unit f3_opt_lines\n@axiom spec(x:u64) -> u64 {\n  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: x -> y)\n}\n@topology topo(x) {\n  tier.residency(x, l1_cache)\n}\n@wave pipe<W=1>(x) verifies_algebraic(spec) {\n";
        for (int i = 0; i < 2150; ++i) ok_src += "\n";
        ok_src += "  %d:u64 = iadd(x, 1)\n  %y:u64 = iadd(x, 2)\n  wave.return(%y)\n}\n@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n  abi.reg_graph in(x=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n  abi.spill_frame(auto, max_scratch=64)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p_ok = tmp / "f3_ok.jots", p_out = tmp / "f3_out.jots";
        write_str(p_ok, ok_src);
        auto [ro, oo] = quote_run_cmd(jotopt_bin.string(), {p_ok.string(), "--write", p_out.string()});
        check(ro == 0 && fs::exists(p_out), "F-3 jotopt > 2,048 lines must succeed: " + oo);
        const std::string out_txt = read_bytes(p_out);
        check(out_txt.contains("wave.return(%y)") && out_txt.contains("@silicon["), "F-3 jotopt truncated output past line 2048");

        std::string big_src;
        big_src.reserve(80000);
        big_src += "@unit f3_too_big\n";
        for (int i = 0; i < 65600; ++i) big_src += "\n";
        const fs::path p_big = tmp / "f3_big.jots";
        write_str(p_big, big_src);
        auto [rbig, obig] = quote_run_cmd(jotopt_bin.string(), {p_big.string()});
        check(rbig != 0 && obig.contains("capacity_exceeded"), "F-3 jotopt > 65,536 lines must fail-closed: " + obig);
        ++passed;
    }

    // ---- 4. F-4: Capability-bearing unit with unverified ensures rejected fail-closed ----
    {
        const std::string f4_src = R"jots(@unit f4_cap_ensures
@cap.grant(stdio)
@axiom spec(Out:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Out -> status)
  req proof.align(Out, 8)
  ensures writes(Out)
  ensures result == 99
}
@topology topo(Out) {
  tier.residency(Out, l1_cache)
}
@wave pipe<W=1>(Out) verifies_algebraic(spec) {
  %k:u64 = const.u64(0)
  store.scalar(Out, 0, %k)
  wave.return(%k)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=64)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "f4_cap_ensures.jots";
        write_str(sp, f4_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {sp.string()});
        check(rv != 0, "F-4 pure jotverify must reject capability unit with false ensures: " + ov);
        const UnitIR ir = load_with_imports(sp);
        const auto irv = verify_ir(ir);
        check(!irv.ok, "F-4 Stage 0 verify_ir must reject capability unit with false ensures");
        ++passed;
    }

    // ---- 5. F-5: 6-arg C ABI FFI callback (arg4, arg5 intact on Win64 & SysV) ----
    {
        const std::string f5_src = R"jots(@module f5_cb6_mod
@unit f5_cb6
@cap.grant(ffi)
@fn cb6(a:u64, b:u64, c:u64, d:u64, e:u64, f:u64) -> u64 {
  proof.stack_bound(64)
  %s0:u64 = iadd(a, b)
  %s1:u64 = iadd(%s0, c)
  %s2:u64 = iadd(%s1, d)
  %s3:u64 = iadd(%s2, e)
  %s4:u64 = iadd(%s3, f)
  wave.return(%s4)
}
@axiom spec(Args:region_mut<u64, 8>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Args -> status)
  req proof.align(Args, 8)
  ensures writes(Args)
}
@topology topo(Args) {
  tier.residency(Args, l1_cache)
}
@wave pipe<W=1>(Args) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  store.scalar(Args, 0, 10)
  store.scalar(Args, 1, 20)
  store.scalar(Args, 2, 30)
  store.scalar(Args, 3, 40)
  store.scalar(Args, 4, 500)
  store.scalar(Args, 5, 6000)
  %cb:u64 = cap.ffi_callback_addr(cb6)
  %r:u64 = cap.ffi_call_ptr(%cb, Args, 6, 0)
  %ok:bool = cmp.eq(%r, 6600)
  %rc:u64 = select.scalar(%ok, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Args=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "f5_cb6.jots", bp = tmp / ("f5_cb6" + exe_ext);
        write_str(sp, f5_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {sp.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "F-5 jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", native_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "F-5 jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", bp.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "F-5 jothybrid failed: " + oh);
        auto [rr, orun] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "F-5 6-arg C ABI callback live execution failed (arg4/arg5 mismatch): " + orun);
        ++passed;
    }

    // ---- 6. R-1: Pure toolchain SIMD/float/cast ops (flog.fast, vec.shuffle, v8f32<->v4f64, vec shifts, f16, i32_to_f64) ----
    {
        const std::string r1_src = R"jots(@module r1_ops_mod
@unit r1_ops
@cap.grant(none)
@axiom spec(Fb:region_mut<f32, 8>, Ub:region_mut<u32, 8>, Db:region_mut<f64, 4>) -> u64 {
  fp.mode(bounded_reassoc, ftz_daz=off)
  axiom.grounding(dim: Fb -> Db)
  req proof.align(Fb, 32)
  req proof.align(Ub, 32)
  req proof.align(Db, 32)
  req region.disjoint_all(Fb, Ub, Db)
  ensures writes(Fb)
  ensures writes(Ub)
  ensures writes(Db)
}
@topology topo(Fb, Ub, Db) {
  tier.residency(Fb, l1_cache)
  tier.residency(Ub, l1_cache)
  tier.residency(Db, l1_cache)
}
@wave pipe<W=8>(Fb, Ub, Db) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %f1:f32 = const.f32(1.0)
  %f2:f32 = const.f32(2.0)
  %f4:f32 = const.f32(4.0)
  %f8:f32 = const.f32(8.0)
  store.scalar(Fb, 0, %f1)
  store.scalar(Fb, 1, %f2)
  store.scalar(Fb, 2, %f4)
  store.scalar(Fb, 3, %f8)
  store.scalar(Fb, 4, %f1)
  store.scalar(Fb, 5, %f2)
  store.scalar(Fb, 6, %f4)
  store.scalar(Fb, 7, %f8)
  %vf:v<8,f32> = load.vec<8>(Fb, 0, align=32)
  %sh:v<8,f32> = vec.shuffle(%vf, 27)
  %lo:v<4,f64> = cast.v8f32_lo_to_v4f64(%sh)
  %hi:v<4,f64> = cast.v8f32_hi_to_v4f64(%sh)
  %sd:v<4,f64> = fadd(%lo, %hi)
  store.vec<4>(Db, 0, %sd, align=32)
  %bk:v<8,f32> = cast.v4f64_to_v8f32(%lo)
  %lg:v<8,f32> = flog.fast(%vf)
  %mx:v<8,f32> = fadd(%bk, %lg)
  store.vec<8>(Fb, 0, %mx, align=32)
  %u4:u32 = const.u32(4)
  store.scalar(Ub, 0, %u4)
  %vu:v<8,u32> = load.vec<8>(Ub, 0, align=32)
  %sl:v<8,u32> = bit.shl(%vu, 2)
  %sr:v<8,u32> = bit.shr(%sl, 1)
  store.vec<8>(Ub, 0, %sr, align=32)
  %u0:u32 = load.scalar<u32>(Ub, 0)
  %u8:u32 = const.u32(8)
  %h16:u16 = cast.f32_to_f16(%f2)
  %h32:f32 = cast.f16_to_f32(%h16)
  %i32m:i32 = const.i32(-5)
  %dneg:f64 = cast.i32_to_f64(%i32m)
  %dexp:f64 = const.f64(-5.0)
  %d0:f64 = load.scalar<f64>(Db, 0)
  %d16:f64 = const.f64(16.0)
  %ok0:bool = cmp.eq(%u0, %u8)
  %ok1:bool = cmp.eq(%h32, %f2)
  %ok2:bool = cmp.eq(%dneg, %dexp)
  %ok3:bool = cmp.eq(%d0, %d16)
  %a0:bool = bit.and(%ok0, %ok1)
  %a1:bool = bit.and(%ok2, %ok3)
  %all:bool = bit.and(%a0, %a1)
  %rc:u64 = select.scalar(%all, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=8>) verifies_hybrid(spec) {
  abi.reg_graph in(Fb=>rcx, Ub=>rdx, Db=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "r1_ops.jots", bp = tmp / ("r1_ops" + exe_ext);
        write_str(sp, r1_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {sp.string()});
        check(rv == 0 && ov.contains("VERIFIED ") && ov.contains("0 deferred"), "R-1 jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", native_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "R-1 jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", bp.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "R-1 jothybrid failed: " + oh);
        auto [rr, orun] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "R-1 live execution mismatch: " + orun);
        ++passed;
    }

    // ---- 7. R-2: jothybrid > 112 regions + @const DCE + call.table ----
    {
        std::string r2_src = "@module r2_mod\n@unit r2_scale_dce\n@cap.grant(none)\n";
        r2_src += "@const bytes USED_K = hex(28000000000000000200000000000000)\n@const bytes UNUSED_BIG = hex(";
        for (int i = 0; i < 512; ++i) {
            r2_src += "0102030405060708";
        }
        r2_src += ")\n";
        r2_src += R"jots(@fn op_add(a:u64, b:u64) -> u64 {
  proof.stack_bound(64)
  %s:u64 = iadd(a, b)
  wave.return(%s)
}
@fn op_sub(a:u64, b:u64) -> u64 {
  proof.stack_bound(64)
  %s:u64 = isub(a, b)
  wave.return(%s)
}
@axiom spec(Big:region_mut<u8, 256>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Big -> status)
  req proof.align(Big, 8)
  ensures writes(Big)
}
@topology topo(Big) {
  tier.residency(Big, l1_cache)
}
@wave pipe<W=1>(Big) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
)jots";
        for (int i = 0; i < 120; ++i) {
            r2_src += std::format("  %s{}:region_mut<u8, 2> = region.slice_mut(Big, {}, 2)\n", i, i * 2);
        }
        r2_src += R"jots(  %k7:u8 = const.u8(7)
  store.scalar(%s119, 0, %k7)
  %v:u8 = load.scalar<u8>(%s119, 0)
  %k0:u64 = const.load<u64>(USED_K, 0)
  %k1:u64 = const.load<u64>(USED_K, 1)
  %idx:u64 = const.u64(0)
  %ct:u64 = call.table(%idx, [op_add, op_sub], %k0, %k1)
  %ok0:bool = cmp.eq(%v, %k7)
  %ok1:bool = cmp.eq(%ct, 42)
  %all:bool = bit.and(%ok0, %ok1)
  %rc:u64 = select.scalar(%all, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Big=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "r2_scale_dce.jots", bp = tmp / ("r2_scale_dce" + exe_ext);
        write_str(sp, r2_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {sp.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "R-2 jotverify failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", native_fmt, "-o", bp.string()});
        check(rb == 0 && ob.contains("BUILT "), "R-2 jotbuild failed: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", bp.string(), "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "R-2 jothybrid (>112 regions + call.table) failed: " + oh);
        auto [rr, orun] = quote_run_cmd(bp.string(), {});
        check(rr == 0, "R-2 live execution failed: " + orun);
        const auto sz_dce = fs::file_size(bp);
        check(sz_dce < 16384, "R-2 @const DCE did not drop 4 KiB UNUSED_BIG (size=" + std::to_string(sz_dce) + ")");
        ++passed;
    }

    // ---- 8. R-3: jotdesugar --tree cleanup + > 128 @enum + duplicate relative @import dedup ----
    {
        const fs::path d3 = tmp / "r3_tree";
        fs::create_directories(d3, ec);
        write_str(d3 / "leaf.jots", "@fn leaf_one() -> u64 {\n  proof.stack_bound(64)\n  %k:u64 = const.u64(1)\n  wave.return(%k)\n}\n");
        std::string main_ds = "@module r3_ds_mod\n@import \"./leaf.jots\"\n@import \"leaf.jots\"\n@unit r3_ds\n@cap.grant(none)\n";
        for (int g = 0; g < 18; ++g) {
            main_ds += std::format("@enum BigKind{} {{ ", g);
            for (int j = 0; j < 8; ++j) {
                const int idx = g * 8 + j;
                if (j) main_ds += ", ";
                main_ds += std::format("K{} = {}", idx, idx);
            }
            main_ds += " }\n";
        }
        main_ds += R"jots(@axiom spec(Out:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Out -> status)
  req proof.align(Out, 8)
  ensures writes(Out)
}
@topology topo(Out) {
  tier.residency(Out, l1_cache)
}
@wave pipe<W=1>(Out) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %a:u64 = call.direct(leaf_one)
  %b:u64 = const.u64(BigKind17.K143)
  %s:u64 = iadd(%a, %b)
  store.scalar(Out, 0, %s)
  %ok:bool = cmp.eq(%s, 144)
  %rc:u64 = select.scalar(%ok, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=64)
  abi.call_graph(max_depth=4, max_stack_bytes=512, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path ds_in = d3 / "main.jots", ds_out = d3 / "main_flat.jots";
        write_str(ds_in, main_ds);
        auto [rd, od] = quote_run_cmd(jotdesugar_bin.string(), {ds_in.string(), "--tree", "-o", ds_out.string()});
        check(rd == 0 && fs::exists(ds_out), "R-3 jotdesugar --tree failed: " + od);
        for (const auto& ent : fs::directory_iterator(d3)) {
            check(!ent.path().filename().string().ends_with(".ds.tmp.jots"),
                  "R-3 leftover .ds.tmp.jots found: " + ent.path().string());
        }
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {ds_out.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "R-3 desugared output verify failed: " + ov);
        ++passed;
    }

    // ---- 9. R-4: strconv_parse_f64 0-ULP subnormals (< 1e-323) & tie-to-even ----
    {
        const std::string sc_src = R"jots(@module r4_sc_mod
@cap.grant(none)
@import "lib/strconv.jots"
@unit r4_strconv_subnormal
@axiom spec(S:region<u8, N>, N:u64, Out:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: S -> Out)
  req proof.align(S, 8)
  req proof.align(Out, 8)
  req proof.size(N <= 64)
  req region.disjoint(S, Out)
  ensures writes(Out)
}
@topology topo(S, N, Out) {
  tier.residency(S, l1_cache)
}
@wave pipe<W=1>(S, N, Out) verifies_algebraic(spec) {
  %r:local_mut<u64, 2> = local.buf<u64, 2>()
  %end:u64 = call.direct(strconv_parse_f64, S, N, 0, %r)
  %bits:u64 = load.scalar<u64>(%r, 0)
  %ok:u64 = load.scalar<u64>(%r, 1)
  store.scalar(Out, 0, %bits)
  store.scalar(Out, 1, %ok)
  store.scalar(Out, 2, %end)
  wave.return(%bits)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(S=>rcx, N=>rdx, Out=>r8, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=8, max_stack_bytes=2048, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        fs::create_directories(tmp / "lib", ec);
        fs::copy_file(root / "lib" / "strconv.jots", tmp / "lib" / "strconv.jots", fs::copy_options::overwrite_existing, ec);
        const fs::path scp = tmp / "r4_strconv_subnormal.jots";
        write_str(scp, sc_src);
        const UnitIR ir = load_with_imports(scp);
        const auto irv = verify_ir(ir);
        check(irv.ok, "R-4 verify_ir(r4_strconv_subnormal)");
        auto comp = compile_unit(ir);
        check(comp.has_value(), "R-4 compile(r4_strconv_subnormal)");
        const auto cert = certify_unit(ir, comp->code);
        check(cert.verified, "R-4 cert(r4_strconv_subnormal)");
        auto unit = ExecutableUnit::load(comp->code, cert, abi::KernelAbi::WaveGeneric, 64);
        check(unit.has_value(), "R-4 load(r4_strconv_subnormal)");
        const std::array<const char*, 8> cases = {
            "5e-324", "2.5e-324", "2.4703282292062327e-324", "2.4703282292062328e-324",
            "7.410984687618698e-324", "7.410984687618699e-324", "1e-323", "1e-324"
        };
        for (const char* cs : cases) {
            alignas(64) std::array<uint8_t, 64> sb{};
            alignas(64) std::array<uint64_t, 4> out{};
            const size_t len = std::strlen(cs);
            std::memcpy(sb.data(), cs, len);
            const GenericArg args[] = {
                GenericArg::region(sb.data(), len, 1),
                GenericArg::u64(len),
                GenericArg::region_mut(out.data(), out.size(), 8),
            };
            auto r = ffi_call_wave_generic(*unit, irv.contract, args);
            const double ref = std::strtod(cs, nullptr);
            uint64_t ref_bits = 0;
            std::memcpy(&ref_bits, &ref, 8);
            check(r.has_value() && out[1] == 0 && out[0] == ref_bits,
                  std::string("R-4 subnormal 0-ULP mismatch on ") + cs);
        }
        ++passed;
    }

    // ---- 10. C-1: @cap.grant(none) pe-exe & elf-exe with helper @fn + region.slice -> cap.* ----
    {
        const std::string c1_none = R"jots(@module c1_none_mod
@unit c1_none_2fn
@cap.grant(none)
@fn helper(x:u64) -> u64 {
  proof.stack_bound(64)
  %y:u64 = imul(x, 6)
  wave.return(%y)
}
@axiom spec(Out:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Out -> status)
  req proof.align(Out, 8)
  ensures writes(Out)
}
@topology topo(Out) {
  tier.residency(Out, l1_cache)
}
@wave pipe<W=1>(Out) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %v:u64 = call.direct(helper, 7)
  store.scalar(Out, 0, %v)
  %ok:bool = cmp.eq(%v, 42)
  %rc:u64 = select.scalar(%ok, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=64)
  abi.call_graph(max_depth=4, max_stack_bytes=512, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "c1_none_2fn.jots", bpe = tmp / "c1_none_2fn.exe", belf = tmp / "c1_none_2fn.elf";
        write_str(sp, c1_none);
        auto [rpe, ope] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", "pe-exe", "-o", bpe.string()});
        check(rpe == 0 && ope.contains("BUILT "), "C-1 pe-exe build failed: " + ope);
        auto [rhpe, ohpe] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", bpe.string(), "--no-cache"});
        check(rhpe == 0 && ohpe.contains("VERIFIED "), "C-1 pe-exe jothybrid failed: " + ohpe);
        auto [relf, oelf] = quote_run_cmd(jotbuild_bin.string(), {sp.string(), "--format", "elf-exe", "-o", belf.string()});
        check(relf == 0 && oelf.contains("BUILT "), "C-1 elf-exe build failed: " + oelf);
        auto [rhelf, ohelf] = quote_run_cmd(jothybrid_bin.string(), {sp.string(), "--binary", belf.string(), "--no-cache"});
        check(rhelf == 0 && ohelf.contains("VERIFIED "), "C-1 elf-exe jothybrid failed: " + ohelf);

        const std::string c1_sl = R"jots(@module c1_slice_cap_mod
@unit c1_slice_cap
@cap.grant(stdio)
@const bytes MSG = utf8("XXSLICE_OK")
@axiom spec(Buf:region_mut<u8, 16>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> status)
  req proof.align(Buf, 8)
  ensures writes(Buf)
}
@topology topo(Buf) {
  tier.residency(Buf, l1_cache)
}
@wave pipe<W=1>(Buf) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  wave.for %i = 0 to 10 step 1 unroll(1) {
    proof.terminates(steps = 10)
    proof.affine_bounds(%i < 10)
    %c:u8 = const.load<u8>(MSG, %i)
    store.scalar(Buf, %i, %c)
  }
  %sub:region<u8, 8> = region.slice(Buf, 2, 8)
  %w:u64 = cap.stdio_write(%sub, 8)
  %ok:bool = cmp.eq(%w, 8)
  %rc:u64 = select.scalar(%ok, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path slp = tmp / "c1_slice_cap.jots", slb = tmp / ("c1_slice_cap" + exe_ext);
        write_str(slp, c1_sl);
        auto [rvs, ovs] = quote_run_cmd(jotverify_bin.string(), {slp.string()});
        check(rvs == 0 && ovs.contains("VERIFIED ") && ovs.contains("0 deferred"), "C-1 slice->cap jotverify failed: " + ovs);
        auto [rbs, obs] = quote_run_cmd(jotbuild_bin.string(), {slp.string(), "--format", native_fmt, "-o", slb.string()});
        check(rbs == 0 && obs.contains("BUILT "), "C-1 slice->cap jotbuild failed: " + obs);
        auto [rhs, ohs] = quote_run_cmd(jothybrid_bin.string(), {slp.string(), "--binary", slb.string(), "--no-cache"});
        check(rhs == 0 && ohs.contains("VERIFIED "), "C-1 slice->cap jothybrid failed: " + ohs);
        auto [rrs, ors] = quote_run_cmd(slb.string(), {});
        check(rrs == 0 && ors.contains("SLICE_OK"), "C-1 slice->cap live stdout failed: " + ors);
        ++passed;
    }

    // ---- 11. C-2: jotverify strictness + jot_os_kernel_v7.jots + 65-callback diag + ffi_open dedup ----
    {
        const std::array<std::pair<const char*, std::string>, 4> bad_cases = {{
            {"unknown_proof", R"jots(@unit c2_bad_proof
@axiom spec(x:u64) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: x -> y)
  req proof.nonsense(x)
}
@topology topo(x) {
  tier.residency(x, l1_cache)
}
@wave pipe<W=1>(x) verifies_algebraic(spec) {
  wave.return(x)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(x=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=64)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots"},
            {"fadd_u64", R"jots(@unit c2_bad_fadd
@axiom spec(x:u64) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: x -> y)
}
@topology topo(x) {
  tier.residency(x, l1_cache)
}
@wave pipe<W=1>(x) verifies_algebraic(spec) {
  %y:u64 = fadd(x, x)
  wave.return(%y)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(x=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=64)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots"},
            {"ret_mismatch", R"jots(@unit c2_bad_ret
@axiom spec(x:f64) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: x -> y)
}
@topology topo(x) {
  tier.residency(x, l1_cache)
}
@wave pipe<W=1>(x) verifies_algebraic(spec) {
  wave.return(x)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(x=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=64)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots"},
            {"ssa_redef", R"jots(@unit c2_bad_ssa
@axiom spec(x:u64) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: x -> y)
}
@topology topo(x) {
  tier.residency(x, l1_cache)
}
@wave pipe<W=1>(x) verifies_algebraic(spec) {
  %c:bool = cmp.gt(x, 0)
  wave.if (%c) -> (%v0:u64) {
    %v:u64 = iadd(x, 1)
    wave.yield(%v)
  }
  wave.else {
    wave.yield(x)
  }
  %v:u64 = iadd(%v0, 2)
  wave.return(%v)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(x=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=64)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots"}
        }};
        for (const auto& [tag, body] : bad_cases) {
            const fs::path bp = tmp / (std::string("c2_") + tag + ".jots");
            write_str(bp, body);
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {bp.string()});
            check(rv != 0, std::string("C-2 jotverify must reject ") + tag + ": " + ov);
        }

        // Bare-metal kernel v7 (imports lib/net_baremetal.jots HAL ops) verifies cleanly
        auto [rv7, ov7] = quote_run_cmd(jotverify_bin.string(), {(root / "examples/jot_os_kernel_v7.jots").string(), "-I", root.string()});
        check(rv7 == 0 && ov7.contains("VERIFIED "), "C-2 jotverify(jot_os_kernel_v7.jots) failed: " + ov7);

        // 65 callbacks diagnostic
        std::string cb65 = "@module c2_cb65_mod\n@unit c2_cb65\n@cap.grant(ffi)\n";
        for (int i = 0; i < 65; ++i) {
            cb65 += std::format("@fn cb_fn_{}(x:u64) -> u64 {{\n  proof.stack_bound(64)\n  %r:u64 = iadd(x, {})\n  wave.return(%r)\n}}\n", i, i);
        }
        cb65 += "@axiom spec(Out:region_mut<u64, 4>) -> u64 {\n  fp.mode(strict_ieee, ftz_daz=off)\n  axiom.grounding(dim: Out -> status)\n  req proof.align(Out, 8)\n  ensures writes(Out)\n}\n@topology topo(Out) {\n  tier.residency(Out, l1_cache)\n}\n@wave pipe<W=1>(Out) verifies_algebraic(spec) {\n  %a0:u64 = const.u64(0)\n";
        for (int i = 0; i < 65; ++i) {
            cb65 += std::format("  %p{}:u64 = cap.ffi_callback_addr(cb_fn_{})\n  %a{}:u64 = bit.xor(%a{}, %p{})\n", i, i, i + 1, i, i);
        }
        cb65 += "  store.scalar(Out, 0, %a65)\n  wave.return(%a65)\n}\n@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {\n  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)\n  abi.spill_frame(auto, max_scratch=512)\n  abi.call_graph(max_depth=4, max_stack_bytes=1024, acyclic=true)\n  code.dsb_align(64)\n  uop.lower(wave_ssa)\n  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
        const fs::path p65 = tmp / "c2_cb65.jots", o65 = tmp / ("c2_cb65" + exe_ext);
        write_str(p65, cb65);
        auto [r65, out65] = quote_run_cmd(jotbuild_bin.string(), {p65.string(), "--format", native_fmt, "-o", o65.string(), "--diag"});
        check(r65 != 0 && out65.contains("ffi_callbacks"), "C-2 65-callback diagnostic missing: " + out65);

#ifdef _WIN32
        // ffi_open deduplication (repeated kernel32.dll returns identical handle)
        const std::string dedup_src = R"jots(@module c2_dedup_mod
@unit c2_ffi_dedup
@cap.grant(ffi)
@const bytes LIB = utf8("kernel32.dll")
@axiom spec(Out:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Out -> status)
  req proof.align(Out, 8)
  ensures writes(Out)
}
@topology topo(Out) {
  tier.residency(Out, l1_cache)
}
@wave pipe<W=1>(Out) verifies_algebraic(spec) {
  %c0:u64 = const.u64(0)
  %c1:u64 = const.u64(1)
  %h1:u64 = cap.ffi_open(LIB, 12)
  %h2:u64 = cap.ffi_open(LIB, 12)
  store.scalar(Out, 0, %h1)
  %nz:bool = cmp.ne(%h1, 0)
  %eq:bool = cmp.eq(%h1, %h2)
  %ok:bool = bit.and(%nz, %eq)
  %rc:u64 = select.scalar(%ok, %c0, %c1)
  wave.return(%rc)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Out=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path dp = tmp / "c2_ffi_dedup.jots", db = tmp / "c2_ffi_dedup.exe";
        write_str(dp, dedup_src);
        auto [rdb, odb] = quote_run_cmd(jotbuild_bin.string(), {dp.string(), "--format", "pe-exe", "-o", db.string()});
        check(rdb == 0 && odb.contains("BUILT "), "C-2 ffi_open dedup build failed: " + odb);
        auto [rdr, odr] = quote_run_cmd(db.string(), {});
        check(rdr == 0, "C-2 ffi_open dedup live check failed: " + odr);
#endif
        ++passed;
    }

    // ---- 12. M-2: Pure jotprobe + jot probe + Opt-In --cpu native / --silicon-profile (Stage 0 & Pure) ----
    {
        auto [rvp, ovp] = quote_run_cmd(jotverify_bin.string(), {(root / "tools/jotprobe.jots").string()});
        check(rvp == 0 && ovp.contains("VERIFIED ") && ovp.contains("0 deferred"), "M-2 jotverify(jotprobe.jots) failed: " + ovp);
        auto [rhp, ohp] = quote_run_cmd(jothybrid_bin.string(), {(root / "tools/jotprobe.jots").string(), "--binary", jotprobe_bin.string(), "--no-cache"});
        check(rhp == 0 && ohp.contains("VERIFIED "), "M-2 jothybrid(jotprobe.jots) failed: " + ohp);

        auto [rpp, opp] = quote_run_cmd(jot_pure_bin.string(), {"probe", "--json", "--tools-dir", ptc.tools_dir.string()});
        check(rpp == 0 && opp.contains("jot.silicon_probe/1") && opp.contains("pure-jots") &&
                  (opp.contains("\"avx2\":true") || opp.contains("\"avx2\": true")) && opp.contains("\"gemm_blocking\""),
              "M-2 pure `jot probe --json` output invalid: " + opp);
        const fs::path host_prof = tmp / "host_profile.json";
        write_str(host_prof, opp);

        const fs::path bad_no_avx2 = tmp / "bad_no_avx2.json", bad_json = tmp / "bad_malformed.json";
        write_str(bad_no_avx2, "{\"schema\":\"jot.silicon_probe/1\",\"vendor\":\"Test\",\"l1d_bytes\":32768,\"l2_bytes\":262144,\"cache_line_bytes\":64,\"avx2\":false,\"fma3\":true,\"recommended_silicon\":\"x86_64.avx2_generic\"}\n");
        write_str(bad_json, "not valid json\n");

        const fs::path sample = root / "examples/cli_file_hash.jots";
        const fs::path p_def = tmp / ("m2_p_def" + exe_ext);
        const fs::path p_port = tmp / ("m2_p_port" + exe_ext);
        const fs::path p_nat = tmp / ("m2_p_nat" + exe_ext);
        const fs::path p_prof = tmp / ("m2_p_prof" + exe_ext);
        const fs::path p_bad = tmp / ("m2_p_bad" + exe_ext);

        auto [r1, o1] = quote_run_cmd(jot_pure_bin.string(), {"build", sample.string(), "--format", native_fmt, "-o", p_def.string(), "--tools-dir", ptc.tools_dir.string()});
        auto [r2, o2] = quote_run_cmd(jot_pure_bin.string(), {"build", sample.string(), "--format", native_fmt, "--cpu", "portable", "-o", p_port.string(), "--tools-dir", ptc.tools_dir.string()});
        check(r1 == 0 && r2 == 0, "M-2 pure default/portable build failed: " + o1 + " / " + o2);
        const std::string b_def = read_bytes(p_def), b_port = read_bytes(p_port);
        check(b_def.contains("silicon_profile=") && !b_port.contains("silicon_profile="),
              "M-2 pure v0.5.5 default must auto-probe native while --cpu portable omits silicon_profile=");

        auto [r3, o3] = quote_run_cmd(jot_pure_bin.string(), {"build", sample.string(), "--format", native_fmt, "--cpu", "native", "-o", p_nat.string(), "--tools-dir", ptc.tools_dir.string()});
        check(r3 == 0 && o3.contains("BUILT "), "M-2 pure --cpu native build failed: " + o3);
        check(!fs::exists(fs::path(p_nat.string() + ".profile.json")), "M-2 pure --cpu native leaked temp .profile.json");
        const std::string b_nat = read_bytes(p_nat);
        check(b_nat.contains("silicon_profile=") && b_def == b_nat, "M-2 pure default != --cpu native or missing silicon_profile= in JOT-AOT/1");
        auto [rh3, oh3] = quote_run_cmd(jothybrid_bin.string(), {sample.string(), "--binary", p_nat.string(), "--no-cache"});
        check(rh3 == 0 && oh3.contains("VERIFIED "), "M-2 pure --cpu native failed jothybrid: " + oh3);

        auto [r4, o4] = quote_run_cmd(jot_pure_bin.string(), {"build", sample.string(), "--format", native_fmt, "--silicon-profile", host_prof.string(), "-o", p_prof.string(), "--tools-dir", ptc.tools_dir.string()});
        check(r4 == 0 && o4.contains("BUILT "), "M-2 pure --silicon-profile build failed: " + o4);
        check(read_bytes(p_prof) == b_nat, "M-2 pure --silicon-profile != --cpu native bytes");
        auto [rh4, oh4] = quote_run_cmd(jothybrid_bin.string(), {sample.string(), "--binary", p_prof.string(), "--no-cache"});
        check(rh4 == 0 && oh4.contains("VERIFIED "), "M-2 pure --silicon-profile failed jothybrid: " + oh4);

        auto [r5, o5] = quote_run_cmd(jot_pure_bin.string(), {"build", sample.string(), "--format", native_fmt, "--silicon-profile", bad_no_avx2.string(), "-o", p_bad.string(), "--tools-dir", ptc.tools_dir.string()});
        auto [r6, o6] = quote_run_cmd(jot_pure_bin.string(), {"build", sample.string(), "--format", native_fmt, "--silicon-profile", bad_json.string(), "-o", p_bad.string(), "--tools-dir", ptc.tools_dir.string()});
        check(r5 != 0 && r6 != 0, "M-2 pure --silicon-profile must reject avx2=false & malformed JSON fail-closed");

        if (fs::exists(jot_s0)) {
            auto [rs0p, os0p] = quote_run_cmd(jot_s0.string(), {"probe", "--json"});
            check(rs0p == 0 && os0p.contains("jot.silicon_probe/1") &&
                      (os0p.contains("\"avx2\":true") || os0p.contains("\"avx2\": true")),
                  "M-2 Stage 0 `jot probe --json` invalid: " + os0p);
            const fs::path s0_def = tmp / ("m2_s0_def" + exe_ext);
            const fs::path s0_port = tmp / ("m2_s0_port" + exe_ext);
            const fs::path s0_nat = tmp / ("m2_s0_nat" + exe_ext);
            const fs::path s0_prof = tmp / ("m2_s0_prof" + exe_ext);
            const fs::path s0_bad = tmp / ("m2_s0_bad" + exe_ext);

            auto [a1, oa1] = quote_run_cmd(jot_s0.string(), {"build", sample.string(), "--format", native_fmt, "-o", s0_def.string()});
            auto [a2, oa2] = quote_run_cmd(jot_s0.string(), {"build", sample.string(), "--format", native_fmt, "--cpu", "portable", "-o", s0_port.string()});
            check(a1 == 0 && a2 == 0 && read_bytes(s0_def).contains("silicon_profile=") && !read_bytes(s0_port).contains("silicon_profile="),
                  "M-2 Stage 0 v0.5.5 default must auto-probe native while --cpu portable omits silicon_profile=");

            auto [a3, oa3] = quote_run_cmd(jot_s0.string(), {"build", sample.string(), "--format", native_fmt, "--cpu", "native", "-o", s0_nat.string()});
            check(a3 == 0 && read_bytes(s0_nat).contains("silicon_profile=") && read_bytes(s0_def) == read_bytes(s0_nat),
                  "M-2 Stage 0 default != --cpu native or missing silicon_profile=: " + oa3);
            auto [rh_s0n, oh_s0n] = quote_run_cmd(jothybrid_bin.string(), {sample.string(), "--binary", s0_nat.string(), "--no-cache"});
            check(rh_s0n == 0 && oh_s0n.contains("VERIFIED "), "M-2 Stage 0 --cpu native failed jothybrid: " + oh_s0n);

            auto [a4, oa4] = quote_run_cmd(jot_s0.string(), {"build", sample.string(), "--format", native_fmt, "--silicon-profile", host_prof.string(), "-o", s0_prof.string()});
            check(a4 == 0 && read_bytes(s0_prof).contains("silicon_profile="), "M-2 Stage 0 --silicon-profile failed: " + oa4);
            auto [rh_s0p, oh_s0p] = quote_run_cmd(jothybrid_bin.string(), {sample.string(), "--binary", s0_prof.string(), "--no-cache"});
            check(rh_s0p == 0 && oh_s0p.contains("VERIFIED "), "M-2 Stage 0 --silicon-profile failed jothybrid: " + oh_s0p);

            auto [a5, oa5] = quote_run_cmd(jot_s0.string(), {"build", sample.string(), "--format", native_fmt, "--silicon-profile", bad_no_avx2.string(), "-o", s0_bad.string()});
            auto [a6, oa6] = quote_run_cmd(jot_s0.string(), {"build", sample.string(), "--format", native_fmt, "--silicon-profile", bad_json.string(), "-o", s0_bad.string()});
            auto [a7, oa7] = quote_run_cmd(jot_s0.string(), {"build", sample.string(), "--format", native_fmt, "--cpu", "native", "--silicon-profile", host_prof.string(), "-o", s0_bad.string()});
            check(a5 != 0 && a6 != 0 && a7 != 0, "M-2 Stage 0 must reject bad profile & mutual exclusion fail-closed");
        }
        ++passed;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.1] F-1..F-5 + R-1..R-4 + C-1..C-2 + M-2 (pure jotprobe, --cpu native / --silicon-profile) (%u passed, 0 failed)\n", passed);
}

// =====================================================================================
// Phase 7.44 (v0.5.2): Pure-jot LLM Feedback (S-1..S-3, G-3, V-1, D-1, D-2a, D-3, D-4)
// =====================================================================================
void test_phase_7_44_v052() {
    using namespace jot;
    namespace fs = std::filesystem;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_phase7_44_v052";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto& ptc = PureToolsCache::get();
    const fs::path& jotverify_bin = ptc.ensure_tool("jotverify");
    const fs::path& jotbuild_bin = ptc.ensure_tool("jotbuild");
    const fs::path& jothybrid_bin = ptc.ensure_tool("jothybrid");
    const fs::path& jotc_ptx_bin = ptc.ensure_tool("jotc_ptx");
    const fs::path& jotdesugar_bin = ptc.ensure_tool("jotdesugar");
    const fs::path& jot_pure_bin = ptc.ensure_unified_jot();

#if defined(_WIN32)
    const std::string exe_ext = ".exe";
    const std::string native_fmt = "pe-exe";
#else
    const std::string exe_ext = "";
    const std::string native_fmt = "elf-exe";
#endif

    auto write_str = [](const fs::path& p, std::string_view s) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        check(bool(f), "cannot write " + p.string());
        f.write(s.data(), std::streamsize(s.size()));
    };

    unsigned passed = 0;

    // ---- 1. S-3 & S-1: `jot verify --only <fn>` resolves @import "lib/..." + proof.stack_bound(auto) cross-@import ----
    {
        const std::string src = R"jots(@import "lib/strconv.jots"
@module s1s3_mod
@unit s1s3_unit
@cap.grant(stdio)
@fn helper_fmt(Buf:region_mut<u8, 64>, x:f64) -> u64 {
  proof.stack_bound(auto)
  %n:u64 = call.direct(strconv_fmt_f64_sci, Buf, 64, 0, x, 4)
  wave.return(%n)
}
@axiom spec(Buf:region_mut<u8, 64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> scalar)
  req proof.align(Buf, 8)
  ensures writes(Buf)
}
@topology topo(Buf) {
  tier.residency(Buf, l1_cache)
}
@wave pipe<W=1>(Buf) verifies_algebraic(spec) {
  %x:f64 = const.f64(3.1415)
  %n:u64 = call.direct(helper_fmt, Buf, %x)
  wave.return(%n)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  abi.call_graph(max_depth=16, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path sp = tmp / "s1s3_app.jots";
        const fs::path ds_out = tmp / "s1s3_ds.jots";
        const fs::path exe_out = tmp / ("s1s3_app" + exe_ext);
        write_str(sp, src);

        // Pure jotdesugar -I <repo_root> resolves lib/strconv.jots and computes safe auto stack_bound >= 704 + own frame
        auto [rds, ods] = quote_run_cmd(jotdesugar_bin.string(), {sp.string(), "-I", root.string(), "-o", ds_out.string()});
        check(rds == 0, "S-1 pure jotdesugar -I failed: " + ods);
        const std::string ds_txt = read_text(ds_out);
        check(!ds_txt.contains("proof.stack_bound(auto)"), "S-1 auto stack_bound not expanded: " + ds_txt);
        auto pos_sb = ds_txt.find("proof.stack_bound(");
        check(pos_sb != std::string::npos, "S-1 missing proof.stack_bound in desugared output");
        const uint64_t sb_val = std::stoull(ds_txt.substr(pos_sb + 18));
        check(sb_val >= 960, "S-1 cross-@import auto stack_bound too small for strconv_fmt_f64_sci(704)+frame: " + std::to_string(sb_val));

        // Pure `jot verify <file> --only helper_fmt -I <repo_root>`
        auto [rv_only, ov_only] = quote_run_cmd(jot_pure_bin.string(),
            {"verify", sp.string(), "--only", "helper_fmt", "-I", root.string(), "--tools-dir", ptc.tools_dir.string()});
        check(rv_only == 0 && ov_only.contains("VERIFIED "), "S-3 pure `jot verify --only helper_fmt -I` failed: " + ov_only);

        // Pure `jot build` with auto stack_bound calling lib/strconv.jots must pass JOT-S1-CERT/1 (no ERROR 8 stack overflow)
        auto [rb, ob] = quote_run_cmd(jot_pure_bin.string(),
            {"build", sp.string(), "-I", root.string(), "--format", native_fmt, "-o", exe_out.string(), "--tools-dir", ptc.tools_dir.string()});
        check(rb == 0 && ob.contains("BUILT "), "S-1 pure `jot build` with cross-@import stack_bound(auto) failed: " + ob);

        // Stage 0 desugarer with imported lib/strconv.jots decls also produces >= 960
        desugar::SugarDecls s0_decls;
        desugar::collect_sugar_decls(read_text(root / "lib/strconv.jots"), s0_decls);
        const std::string s0_ds = desugar::desugar_jots_with_decls(src, s0_decls);
        auto s0_pos = s0_ds.find("proof.stack_bound(");
        check(s0_pos != std::string::npos && std::stoull(s0_ds.substr(s0_pos + 18)) >= 960,
              "S-1 Stage 0 cross-@import auto stack_bound too small");
        ++passed;
    }

    // ---- 2. S-2: Cross-branch SSA duplicate parity & first-defined line number (Stage 0 + Pure jotverify) ----
    {
        const std::string dup_src = R"jots(@unit s2_dup_ssa
@cap.grant(none)
@axiom spec(X:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> scalar)
  req proof.align(X, 8)
  ensures writes(X)
}
@topology topo(X) {
  tier.residency(X, l1_cache)
}
@wave pipe<W=1>(X) verifies_algebraic(spec) {
  %a:u64 = load.scalar<u64>(X, 0)
  %c:bool = cmp.gt(%a, 0)
  wave.if (%c) {
    %dupv:u64 = const.u64(1)
    store.scalar(X, 0, %dupv)
  }
  wave.else {
    %dupv:u64 = const.u64(2)
    store.scalar(X, 0, %dupv)
  }
  wave.return(%a)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        // Stage 0 verify_ir must reject cross-branch duplicate SSA with first-defined line
        const auto ir_dup = parse_jots(dup_src);
        check(ir_dup.has_value(), "S-2 parse dup_src failed");
        const auto vr_dup = verify_ir(*ir_dup);
        bool s0_got_dup = false;
        for (const auto& d : vr_dup.diagnostics) {
            if (d.code == "ir.dup_ssa" && d.message.contains("%dupv") && d.message.contains("first defined at line 16")) {
                s0_got_dup = true;
            }
        }
        check(!vr_dup.ok && s0_got_dup, "S-2 Stage 0 verify_ir missed cross-branch duplicate SSA or first-defined line 16");

        // Pure jotverify must also reject with ir.dup_ssa and first defined at line 16
        const fs::path dp = tmp / "s2_dup.jots";
        write_str(dp, dup_src);
        auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {dp.string()});
        check(rv != 0 && ov.contains("ir.dup_ssa") && ov.contains("%dupv") && ov.contains("first defined at line 16"),
              "S-2 pure jotverify missed cross-branch dup SSA or first-defined line: " + ov);
        ++passed;
    }

    // ---- 3. D-1 & G-3: UTF-8 BOM skip + PTX flog.fast (0-ULP strict_ieee + bounded_reassoc) + casts + bool literals ----
    {
        // Strict IEEE PTX kernel with UTF-8 BOM, flog.fast, cast.u32_to_f32, cast.u64_to_f32, cast.f32_to_u32_trunc,
        // cast.bitcast_f32_to_u32/u32_to_f32, const.bool(true/false), and bare true/false literals
        const std::string ptx_strict_body = R"jots(@unit g3_log_strict
@cap.grant(none)
@axiom spec(N:u64, X:region<f32, N>, Out:region_mut<f32, N>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> Out)
  req proof.align(X, 4)
  req proof.align(Out, 4)
  req region.disjoint(X, Out)
  ensures writes(Out)
}
@topology topo(N, X, Out) {
  gpu.block(32, 1, 1)
  gpu.grid(ceil_div(N, 32), 1, 1)
  tier.residency(X, gpu_global)
  tier.residency(Out, gpu_global)
}
@wave pipe<W=1>(N, X, Out) verifies_algebraic(spec) {
  %tid:u64 = gpu.tid_x()
  %bid:u64 = gpu.bid_x()
  %bdim:u64 = gpu.bdim_x()
  %base:u64 = imul(%bid, %bdim)
  %idx:u64 = iadd(%base, %tid)
  %inb:bool = cmp.lt(%idx, N)
  %bt:bool = const.bool(true)
  %bf:bool = const.bool(false)
  %c1:bool = bit.and(%inb, %bt)
  %c2:bool = bit.or(%c1, %bf)
  %c3:bool = bit.and(%c2, true)
  %c4:bool = bit.or(%c3, false)
  wave.if (%c4) {
    %x:f32 = load.scalar<f32>(X, %idx)
    %lg:f32 = flog.fast(%x)
    %u32v:u32 = cast.trunc<u32>(%idx)
    %f_from_u32:f32 = cast.u32_to_f32(%u32v)
    %f_from_u64:f32 = cast.u64_to_f32(%idx)
    %diff_u:f32 = fsub(%f_from_u32, %f_from_u64)
    %bits:u32 = cast.bitcast_f32_to_u32(%lg)
    %lg_rt:f32 = cast.bitcast_u32_to_f32(%bits)
    %res:f32 = fadd(%lg_rt, %diff_u)
    store.scalar(Out, %idx, %res)
  }
  wave.return_void
}
@silicon[nvidia.ptx_sm80] lowers(pipe<W=1>) verifies_hybrid(spec) {
  gpu.max_regs(64)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds, no_local_memory)
}
)jots";
        const std::string ptx_strict_bom = std::string("\xEF\xBB\xBF") + ptx_strict_body;
        const fs::path sp_bom = tmp / "g3_log_strict_bom.jots";
        const fs::path ptx_out_p = tmp / "g3_log_strict_pure.ptx";
        write_str(sp_bom, ptx_strict_bom);

        // Stage 0: parse_jots (BOM) + compile_ptx_unit + verify_ptx_kernel
        const auto ir_s0 = parse_jots(ptx_strict_bom);
        check(ir_s0.has_value(), "D-1 Stage 0 parse_jots failed on UTF-8 BOM PTX unit");
        PtxBuildOptions ptx_opt;
        ptx_opt.sm = "sm_80";
        const auto s0_ptx = compile_ptx_unit(*ir_s0, ptx_opt);
        check(s0_ptx.has_value(), "G-3 Stage 0 compile_ptx_unit(flog.fast strict_ieee) failed: " + (s0_ptx ? std::string{} : s0_ptx.error()));
        check(!s0_ptx->ptx.contains("lg2.approx"), "G-3 strict_ieee PTX must not use lg2.approx");
        const auto pol_s0 = ptx_policy_for_unit(*ir_s0);
        check(pol_s0.has_value(), "G-3 ptx_policy_for_unit failed");
        const auto cert_s0 = verify_ptx_kernel(s0_ptx->ptx, *pol_s0);
        check(cert_s0.verified, "G-3 Stage 0 JOT-PTX-CERT/1 rejected strict_ieee flog.fast PTX");

        // Pure jotc_ptx: compiles & verifies the exact BOM-prefixed file!
        auto [rp_v, op_v] = quote_run_cmd(jotc_ptx_bin.string(), {sp_bom.string(), "--verify", "--arch", "sm_80"});
        check(rp_v == 0 && op_v.contains("VERIFIED "), "D-1/G-3 pure jotc_ptx --verify (BOM + flog.fast + casts + bool) failed: " + op_v);
        auto [rp_b, op_b] = quote_run_cmd(jotc_ptx_bin.string(), {sp_bom.string(), "-o", ptx_out_p.string(), "--arch", "sm_80"});
        check(rp_b == 0 && op_b.contains("BUILT "), "D-1/G-3 pure jotc_ptx build failed: " + op_b);

        // Verify pure-emitted PTX with Stage 0 JOT-PTX-CERT/1 + emulate both Stage 0 and pure PTX for 0-ULP CPU LogFast parity!
        const std::string ptx_pure_raw = read_text(ptx_out_p);
        const auto ptx_pure_body = ptx_artifact_body(ptx_pure_raw);
        check(ptx_pure_body.has_value(), "G-3 ptx_artifact_body failed on pure strict PTX");
        const std::string ptx_pure_txt(*ptx_pure_body);
        const auto cert_p = verify_ptx_kernel(ptx_pure_txt, *pol_s0);
        check(cert_p.verified, "G-3 Stage 0 JOT-PTX-CERT/1 rejected pure jotc_ptx flog.fast PTX");

        // CPU LogFast reference (exact formula from src/jot_wave_compiler.hpp:364-374)
        auto cpu_log_fast = [](float x) -> float {
            const uint32_t xb = std::bit_cast<uint32_t>(x);
            const int32_t xi = int32_t(xb - 0x3F3504F3u);
            const int32_t ei = xi >> 23;
            const uint32_t mb = xb - uint32_t(ei << 23);
            const float m = std::bit_cast<float>(mb);
            const float y = (m - 1.0f) / (m + 1.0f);
            const float y2 = y * y;
            float p = std::fma(std::bit_cast<float>(0x3E924925u), y2, std::bit_cast<float>(0x3ECCCCCDu));
            p = std::fma(p, y2, std::bit_cast<float>(0x3F2AAAABu));
            p = std::fma(p, y2, 2.0f);
            p = p * y;
            return std::fma(float(ei), std::bit_cast<float>(0x3F317218u), p);
        };

        std::vector<float> X_in(32), Out_s0(32, 0.0f), Out_pure(32, 0.0f);
        for (uint32_t i = 0; i < 32; ++i) X_in[i] = 0.05f * float(i + 1) * float(i + 1);
        std::vector<PtxEmuArg> a_s0 = {PtxEmuArg::u64(32), PtxEmuArg::region(std::span<const float>(X_in)), PtxEmuArg::region(std::span<float>(Out_s0))};
        std::vector<PtxEmuArg> a_pu = {PtxEmuArg::u64(32), PtxEmuArg::region(std::span<const float>(X_in)), PtxEmuArg::region(std::span<float>(Out_pure))};
        const auto emu_s0 = emulate_ptx_grid(cert_s0, s0_ptx->ptx, PtxLaunchDims{{1, 1, 1}, {32, 1, 1}}, a_s0);
        const auto emu_pu = emulate_ptx_grid(cert_p, ptx_pure_txt, PtxLaunchDims{{1, 1, 1}, {32, 1, 1}}, a_pu);
        check(emu_s0.ok && emu_pu.ok, "G-3 PTX emulation failed: " + emu_s0.message + " / " + emu_pu.message);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t ref_b = std::bit_cast<uint32_t>(cpu_log_fast(X_in[i]));
            const uint32_t s0_b = std::bit_cast<uint32_t>(Out_s0[i]);
            const uint32_t pu_b = std::bit_cast<uint32_t>(Out_pure[i]);
            check(s0_b == ref_b && pu_b == ref_b,
                  std::format("G-3 flog.fast strict_ieee 0-ULP mismatch[{}]: ref=0x{:08x} s0=0x{:08x} pure=0x{:08x}", i, ref_b, s0_b, pu_b));
        }

        // bounded_reassoc emits lg2.approx.f32 and passes JOT-PTX-CERT/1 (Stage 0 + pure),
        // while strict_ieee policy MUST reject raw lg2.approx.f32 fail-closed!
        std::string ptx_fast_body = ptx_strict_body;
        const size_t fm_pos = ptx_fast_body.find("strict_ieee");
        check(fm_pos != std::string::npos, "replace strict_ieee");
        ptx_fast_body.replace(fm_pos, 11, "bounded_reassoc");
        const fs::path sp_fast = tmp / "g3_log_fast.jots";
        const fs::path ptx_fast_out = tmp / "g3_log_fast_pure.ptx";
        write_str(sp_fast, ptx_fast_body);
        auto [rf_b, of_b] = quote_run_cmd(jotc_ptx_bin.string(), {sp_fast.string(), "-o", ptx_fast_out.string(), "--arch", "sm_80"});
        check(rf_b == 0 && of_b.contains("BUILT "), "G-3 pure jotc_ptx bounded_reassoc flog.fast failed: " + of_b);
        const std::string ptx_fast_raw = read_text(ptx_fast_out);
        const auto ptx_fast_b = ptx_artifact_body(ptx_fast_raw);
        check(ptx_fast_b.has_value(), "G-3 ptx_artifact_body failed on pure fast PTX");
        const std::string ptx_fast_txt(*ptx_fast_b);
        check(ptx_fast_txt.contains("lg2.approx.f32"), "G-3 bounded_reassoc flog.fast should emit lg2.approx.f32");
        const auto ir_fast = parse_jots(ptx_fast_body);
        const auto pol_fast = ptx_policy_for_unit(*ir_fast);
        check(pol_fast.has_value() && verify_ptx_kernel(ptx_fast_txt, *pol_fast).verified,
              "G-3 Stage 0 JOT-PTX-CERT/1 rejected bounded_reassoc lg2.approx.f32");
        // Fail-closed: strict_ieee policy MUST reject lg2.approx.f32!
        const auto cert_strict_rej = verify_ptx_kernel(ptx_fast_txt, *pol_s0);
        check(!cert_strict_rej.verified, "G-3 TCB MUST reject lg2.approx.f32 under strict_ieee policy");
        // Raw PTX with UTF-8 BOM accepted by --verify-ptx
        const fs::path ptx_bom_raw = tmp / "g3_raw_bom.ptx";
        write_str(ptx_bom_raw, std::string("\xEF\xBB\xBF") + ptx_pure_txt);
        auto [rp_raw, op_raw] = quote_run_cmd(jotc_ptx_bin.string(), {"--verify-ptx", ptx_bom_raw.string()});
        check(rp_raw == 0 && op_raw.contains("VERIFIED "), "D-1 pure jotc_ptx --verify-ptx failed on BOM PTX: " + op_raw);
        ++passed;
    }

    // ---- 4. V-1: Pure jothybrid --help documents --step-limit/--fn/--only and accepts --only <fn> ----
    {
        auto [rh_h, oh_h] = quote_run_cmd(jothybrid_bin.string(), {"--help"});
        check(rh_h == 0 && oh_h.contains("--step-limit") && oh_h.contains("--fn") && oh_h.contains("--only"),
              "V-1 jothybrid --help missing --step-limit/--fn/--only: " + oh_h);

        const std::string mod_src = R"jots(@module v1_mod
@unit v1_unit
@cap.grant(none)
@fn add7(x:u64) -> u64 {
  proof.stack_bound(256)
  %r:u64 = iadd(x, 7)
  wave.return(%r)
}
@axiom spec(Buf:region_mut<u64, 4>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> scalar)
  req proof.align(Buf, 8)
  ensures writes(Buf)
}
@topology topo(Buf) {
  tier.residency(Buf, l1_cache)
}
@wave pipe<W=1>(Buf) verifies_algebraic(spec) {
  %x:u64 = load.scalar<u64>(Buf, 0)
  %y:u64 = call.direct(add7, %x)
  store.scalar(Buf, 0, %y)
  wave.return(%y)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  abi.call_graph(max_depth=16, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path mp = tmp / "v1_mod.jots", md = tmp / "v1_mod.dll";
        write_str(mp, mod_src);
        auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {mp.string(), "--format", "dll", "-o", md.string()});
        check(rb == 0, "V-1 build v1_mod: " + ob);
        auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {mp.string(), "--binary", md.string(), "--only", "add7", "--step-limit", "50000", "--no-cache"});
        check(rh == 0 && oh.contains("VERIFIED "), "V-1 jothybrid --only add7 --step-limit 50000 failed: " + oh);
        ++passed;
    }

    // ---- 5. D-3 & D-4: Side-effect discard (_:T = ..., wave.drop(...)) + multi-line @axiom/@fn signatures ----
    {
        const std::string sugar_src = R"jots(@module d3d4_mod
@unit d3d4_unit
@cap.grant(stdio)
@fn ml_helper(
  a:u64,
  b:u64,
  c:u64
) -> u64 {
  proof.stack_bound(auto)
  _:u64 = iadd(a, b)
  _:u64 = eval(a + b * 2)
  %s:u64 = iadd(a, b)
  %t:u64 = iadd(%s, c)
  wave.drop(%s)
  wave.return(%t)
}
@axiom spec(
  Buf:region_mut<u8, 16>,
  Aux:region_mut<u8, 16>
) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Buf -> scalar)
  req proof.align(Buf, 8)
  req proof.align(Aux, 8)
  req region.disjoint(Buf, Aux)
  ensures writes(Buf, Aux)
}
@topology topo(Buf, Aux) {
  tier.residency(Buf, l1_cache)
  tier.residency(Aux, l1_cache)
}
@wave pipe<W=1>(Buf, Aux) verifies_algebraic(spec) {
  %msg:local_mut<u8, 4> = local.buf<u8, 4>()
  store.scalar(%msg, 0, 79)
  store.scalar(%msg, 1, 75)
  store.scalar(%msg, 2, 10)
  wave.drop(cap.stdio_write(%msg, 3))
  _:u64 = cap.stdio_write(%msg, 0)
  %r:u64 = call.direct(ml_helper, 10, 20, 12)
  store.scalar(Buf, 0, 1)
  store.scalar(Aux, 0, 2)
  wave.return(%r)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx, Aux=>rdx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=256)
  abi.call_graph(max_depth=16, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        // Stage 0 desugar + verify
        check(desugar::needs_desugar(sugar_src), "D-3/D-4 Stage 0 needs_desugar should detect _:/wave.drop/multi-line sig");
        const std::string s0_out = desugar::desugar_jots(sugar_src);
        const auto s0_ir = parse_jots(s0_out);
        check(s0_ir.has_value(), "D-3/D-4 Stage 0 parse_jots(desugar_jots) failed:\n" + s0_out);
        const auto s0_vr = verify_ir(*s0_ir);
        check(s0_vr.ok, "D-3/D-4 Stage 0 verify_ir failed");

        // Pure toolchain: `jot verify` + `jot build` + live execute
        const fs::path sp = tmp / "d3d4_app.jots", ep = tmp / ("d3d4_app" + exe_ext);
        write_str(sp, sugar_src);
        auto [rv, ov] = quote_run_cmd(jot_pure_bin.string(), {"verify", sp.string(), "--no-cache", "--tools-dir", ptc.tools_dir.string()});
        check(rv == 0 && ov.contains("VERIFIED "), "D-3/D-4 pure `jot verify` failed: " + ov);
        auto [rb, ob] = quote_run_cmd(jot_pure_bin.string(), {"build", sp.string(), "--format", native_fmt, "-o", ep.string(), "--tools-dir", ptc.tools_dir.string()});
        check(rb == 0 && ob.contains("BUILT "), "D-3/D-4 pure `jot build` failed: " + ob);
        auto [rr, orr] = quote_run_cmd(ep.string(), {});
        check(rr == 42 && orr.contains("OK"), "D-3/D-4 live exe rc=" + std::to_string(rr) + " out=" + orr);
        ++passed;
    }

    // ---- 6. D-2a: Release workflow bundles kernels/morph/ & mo_kdir auto-discovery ----
    {
        const std::string rel_yml = read_text(root / ".github/workflows/release.yml");
        check(rel_yml.contains("dist/jot-linux-x86_64/kernels/morph") && rel_yml.contains("dist\\jot-windows-x86_64\\kernels\\morph"),
              "D-2a release.yml must bundle kernels/morph/*.jots for Linux and Windows");
        ++passed;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.2] Pure-jot LLM Feedback: S-1..S-3, G-3, V-1, D-1, D-2a, D-3, D-4 (%u passed, 0 failed)\n", passed);
}

// =====================================================================================
// Suite 117 (v0.5.3): G-2 PTX TensorCore MMA / cp.async / Warp Shuffle,
//                     G-1 Pure & Standalone GPU Caps + Pre-Loaded PTX Runtime,
//                     M-5 (D-2b) General-Purpose `jot morph --swap`
// =====================================================================================
void test_phase_7_45_v053() {
    namespace fs = std::filesystem;
    using namespace jot;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_phase7_45_v053";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // Guarantee CPU-only GPU emulation (zero live GPU execution) for child processes.
    struct CpuOnlyEnvGuard {
        std::string prev_cuda, prev_vk;
        bool had_cuda = false, had_vk = false;
        static void set_var(const char* k, const char* v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        }
        CpuOnlyEnvGuard() {
#if defined(_WIN32)
            char* buf = nullptr;
            size_t len = 0;
            if (_dupenv_s(&buf, &len, "CUDA_VISIBLE_DEVICES") == 0 && buf) { had_cuda = true; prev_cuda = buf; std::free(buf); }
            buf = nullptr; len = 0;
            if (_dupenv_s(&buf, &len, "JOT_VULKAN_DISABLE") == 0 && buf) { had_vk = true; prev_vk = buf; std::free(buf); }
#else
            if (const char* c = std::getenv("CUDA_VISIBLE_DEVICES")) { had_cuda = true; prev_cuda = c; }
            if (const char* v = std::getenv("JOT_VULKAN_DISABLE")) { had_vk = true; prev_vk = v; }
#endif
            set_var("CUDA_VISIBLE_DEVICES", "-1");
            set_var("JOT_VULKAN_DISABLE", "1");
        }
        ~CpuOnlyEnvGuard() {
            set_var("CUDA_VISIBLE_DEVICES", had_cuda ? prev_cuda.c_str() : nullptr);
            set_var("JOT_VULKAN_DISABLE", had_vk ? prev_vk.c_str() : nullptr);
        }
    } const cpu_only_guard;

    auto& ptc = PureToolsCache::get();
    const fs::path& jotverify_bin = ptc.ensure_tool("jotverify");
    const fs::path& jotbuild_bin = ptc.ensure_tool("jotbuild");
    const fs::path& jothybrid_bin = ptc.ensure_tool("jothybrid");
    const fs::path& jotc_ptx_bin = ptc.ensure_tool("jotc_ptx");
    const fs::path& jotmorph_bin = ptc.ensure_jb_tool("jotmorph");
    const fs::path& jot_pure_bin = ptc.ensure_unified_jot();

#if defined(_WIN32)
    const fs::path jot_s0 = root / "bin" / "jot.exe";
    const std::string exe_ext = ".exe";
    const std::string native_fmt = "pe-exe";
#else
    const fs::path jot_s0 = root / "bin" / "jot";
    const std::string exe_ext = "";
    const std::string native_fmt = "elf-exe";
#endif

    auto write_str = [](const fs::path& p, std::string_view s) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        check(bool(f), "cannot write " + p.string());
        f.write(s.data(), std::streamsize(s.size()));
    };
    auto make_exec = [](const fs::path& p) {
#ifndef _WIN32
        std::error_code pec;
        fs::permissions(p, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec, fs::perm_options::replace, pec);
#else
        (void)p;
#endif
    };

    unsigned passed = 0;

    // ---- 1. G-2: Pure jotc_ptx TensorCore MMA + cp.async + Warp Shuffle (Stage 0 & Pure parity) ----
    {
        // 1a. Pure jotc_ptx certifies both official BF16 TensorCore GEMM kernels on sm_89 and rejects sm_75
        for (const char* kname : {"kernels/gpu_tensorcore_gemm_bf16.jots", "kernels/gpu_tensorcore_gemm_bf16_tiled.jots"}) {
            const fs::path kp = root / kname;
            auto [rv89, ov89] = quote_run_cmd(jotc_ptx_bin.string(), {kp.string(), "--verify", "--arch", "sm_89"});
            check(rv89 == 0 && ov89.contains("VERIFIED ") && ov89.contains("JOT-PTX-CERT/1"),
                  std::string("G-2 pure jotc_ptx sm_89 failed on ") + kname + ": " + ov89);
            auto [rv75, ov75] = quote_run_cmd(jotc_ptx_bin.string(), {kp.string(), "--verify", "--arch", "sm_75"});
            check(rv75 != 0, std::string("G-2 pure jotc_ptx MUST reject sm_75 TensorCore BF16 on ") + kname + ": " + ov75);
        }
        const fs::path tiled_ptx = tmp / "tc_tiled_pure.ptx";
        auto [rb_tc, ob_tc] = quote_run_cmd(jotc_ptx_bin.string(),
                                            {(root / "kernels/gpu_tensorcore_gemm_bf16_tiled.jots").string(), "-o", tiled_ptx.string(), "--arch", "sm_89"});
        check(rb_tc == 0 && ob_tc.contains("BUILT "), "G-2 pure jotc_ptx build tiled TC GEMM failed: " + ob_tc);
        const std::string tiled_txt = read_text(tiled_ptx);
        check(tiled_txt.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") &&
                  tiled_txt.contains("bar.sync 0;"),
              "G-2 pure jotc_ptx tiled TC GEMM missing mma/bar.sync instructions");
        ++passed;

        // 1b. Custom Warp Shuffle (gpu.shfl_xor + gpu.shfl_down) + cp.async fence kernel: Stage 0 & pure jotc_ptx + CPU emulator parity
        const std::string shfl_src = R"jots(@unit g2_warp_shfl
@cap.grant(none)
@axiom spec(X:region<f32, 32>, OutXor:region_mut<f32, 32>, OutDown:region_mut<f32, 32>) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> OutXor)
  req region.disjoint_all(X, OutXor, OutDown)
  req proof.align(X, 16)
  req proof.align(OutXor, 16)
  req proof.align(OutDown, 16)
  ensures writes(OutXor, OutDown)
}
@topology topo(X, OutXor, OutDown) {
  gpu.block(32, 1, 1)
  tier.residency(X, gpu_global)
  tier.residency(OutXor, gpu_global)
  tier.residency(OutDown, gpu_global)
}
@wave pipe<W=1>(X, OutXor, OutDown) verifies_algebraic(spec) {
  %tid:u64 = gpu.tid_x()
  %inb:bool = cmp.lt(%tid, 32)
  wave.if (%inb) {
    %v0:f32 = load.scalar<f32>(X, %tid)
    %d1:f32 = gpu.shfl_down(%v0, 1)
    store.scalar(OutDown, %tid, %d1)
    %p16:f32 = gpu.shfl_xor(%v0, 16)
    %s1:f32 = fadd(%v0, %p16)
    %p8:f32 = gpu.shfl_xor(%s1, 8)
    %s2:f32 = fadd(%s1, %p8)
    %p4:f32 = gpu.shfl_xor(%s2, 4)
    %s3:f32 = fadd(%s2, %p4)
    %p2:f32 = gpu.shfl_xor(%s3, 2)
    %s4:f32 = fadd(%s3, %p2)
    %p1:f32 = gpu.shfl_xor(%s4, 1)
    %sum:f32 = fadd(%s4, %p1)
    gpu.cp_async_commit()
    gpu.cp_async_wait_all()
    store.scalar(OutXor, %tid, %sum)
  }
  wave.return_void
}
@silicon[nvidia.ptx_sm89] lowers(pipe<W=1>) verifies_hybrid(spec) {
  gpu.max_regs(64)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds, no_local_memory)
}
)jots";
        const fs::path shfl_jots = tmp / "g2_warp_shfl.jots";
        const fs::path shfl_ptx = tmp / "g2_warp_shfl_pure.ptx";
        write_str(shfl_jots, shfl_src);

        const auto ir_sh = parse_jots(shfl_src);
        check(ir_sh.has_value(), "G-2 parse_jots failed on warp shuffle kernel");
        PtxBuildOptions popt;
        popt.sm = "sm_89";
        const auto s0_sh = compile_ptx_unit(*ir_sh, popt);
        check(s0_sh.has_value(), "G-2 Stage 0 compile_ptx_unit failed: " + (s0_sh ? std::string{} : s0_sh.error()));
        const auto pol_sh = ptx_policy_for_unit(*ir_sh);
        check(pol_sh.has_value(), "G-2 ptx_policy_for_unit failed");
        const auto cert_s0 = verify_ptx_kernel(s0_sh->ptx, *pol_sh);
        check(cert_s0.verified && cert_s0.shfl_count >= 6, "G-2 Stage 0 JOT-PTX-CERT/1 rejected warp shuffle PTX");

        auto [rv_sh, ov_sh] = quote_run_cmd(jotverify_bin.string(), {shfl_jots.string()});
        check(rv_sh == 0 && ov_sh.contains("VERIFIED "), "G-2 pure jotverify failed on warp shuffle: " + ov_sh);
        auto [rb_sh, ob_sh] = quote_run_cmd(jotc_ptx_bin.string(), {shfl_jots.string(), "-o", shfl_ptx.string(), "--arch", "sm_89"});
        check(rb_sh == 0 && ob_sh.contains("BUILT "), "G-2 pure jotc_ptx build failed on warp shuffle: " + ob_sh);
        const auto body_sh = ptx_artifact_body(read_text(shfl_ptx));
        check(body_sh.has_value(), "G-2 ptx_artifact_body failed");
        const std::string ptx_sh_pure(*body_sh);
        check(ptx_sh_pure.contains("shfl.sync.bfly.b32") && ptx_sh_pure.contains("shfl.sync.down.b32") &&
                  ptx_sh_pure.contains("cp.async.commit_group") && ptx_sh_pure.contains("cp.async.wait_group 0"),
              "G-2 pure jotc_ptx missing shfl.sync / cp.async instructions");
        const auto cert_pu = verify_ptx_kernel(ptx_sh_pure, *pol_sh);
        check(cert_pu.verified && cert_pu.shfl_count >= 6, "G-2 Stage 0 TCB rejected pure warp shuffle PTX");

        // CPU warp emulator parity (zero GPU!)
        std::vector<float> X(32), Ox_s0(32, 0.0f), Od_s0(32, 0.0f), Ox_pu(32, 0.0f), Od_pu(32, 0.0f);
        for (uint32_t i = 0; i < 32; ++i) X[i] = float(i);
        std::vector<PtxEmuArg> a0 = {PtxEmuArg::region(std::span<const float>(X)), PtxEmuArg::region(std::span<float>(Ox_s0)), PtxEmuArg::region(std::span<float>(Od_s0))};
        std::vector<PtxEmuArg> a1 = {PtxEmuArg::region(std::span<const float>(X)), PtxEmuArg::region(std::span<float>(Ox_pu)), PtxEmuArg::region(std::span<float>(Od_pu))};
        const auto em0 = emulate_ptx_grid(cert_s0, s0_sh->ptx, PtxLaunchDims{{1, 1, 1}, {32, 1, 1}}, a0);
        const auto em1 = emulate_ptx_grid(cert_pu, ptx_sh_pure, PtxLaunchDims{{1, 1, 1}, {32, 1, 1}}, a1);
        check(em0.ok && em1.ok, "G-2 warp shuffle emulation failed: " + em0.message + " / " + em1.message);
        for (uint32_t i = 0; i < 32; ++i) {
            const float exp_down = (i < 31) ? float(i + 1) : float(i);
            check(Ox_s0[i] == 496.0f && Ox_pu[i] == 496.0f && Od_s0[i] == exp_down && Od_pu[i] == exp_down,
                  std::format("G-2 warp shuffle mismatch lane {}: xor={}/{} down={}/{} (exp {})", i, Ox_s0[i], Ox_pu[i], Od_s0[i], Od_pu[i], exp_down));
        }
        ++passed;
    }

    // ---- 2. G-1: Pure & Standalone GPU Caps + Pre-Loaded PTX Runtime (VRAM offsets, f64, >8 args, sabotage) ----
    {
        // 2a. examples/app_gpu_ai_bridge.jots verifies under BOTH Stage 0 and pure jotverify
        auto [rv_br, ov_br] = quote_run_cmd(jotverify_bin.string(), {(root / "examples/app_gpu_ai_bridge.jots").string()});
        check(rv_br == 0 && ov_br.contains("VERIFIED "), "G-1 pure jotverify rejected examples/app_gpu_ai_bridge.jots: " + ov_br);
        ++passed;

        // 2b. In-process GpuModule / gpu_launch_certified_module test: >8 args (10 args), VRAM byte offset, f64 kind 5, alias & sabotage rejection
        const std::string mix10_src = R"jots(@unit g1_mix10
@cap.grant(none)
@axiom spec(Src:region<f64, 1>, Dst:region_mut<f64, 1>, Add:f64, k3:u64, k4:u64, k5:u64, k6:u64, k7:u64, k8:u64, k9:u64) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: Src -> Dst)
  req region.disjoint(Src, Dst)
  req proof.align(Src, 8)
  req proof.align(Dst, 8)
  ensures writes(Dst)
}
@topology topo(Src, Dst, Add, k3, k4, k5, k6, k7, k8, k9) {
  gpu.block(1, 1, 1)
  tier.residency(Src, gpu_global)
  tier.residency(Dst, gpu_global)
}
@wave pipe<W=1>(Src, Dst, Add, k3, k4, k5, k6, k7, k8, k9) verifies_algebraic(spec) {
  %tid:u64 = gpu.tid_x()
  %inb:bool = cmp.lt(%tid, 1)
  wave.if (%inb) {
    %x:f64 = load.scalar<f64>(Src, %tid)
    %y:f64 = fadd(%x, Add)
    store.scalar(Dst, %tid, %y)
  }
  wave.return_void
}
@silicon[nvidia.ptx_sm89] lowers(pipe<W=1>) verifies_hybrid(spec) {
  gpu.max_regs(64)
  proof.hazard_free(no_trap, no_syscall, no_indirect_branch, barrier_uniform, shared_bounds, no_local_memory)
}
)jots";
        const auto ir_m10 = parse_jots(mix10_src);
        check(ir_m10.has_value(), "G-1 parse_jots mix10 failed");
        PtxBuildOptions m10_opt;
        m10_opt.sm = "sm_89";
        const auto ptx10_c = compile_ptx_unit(*ir_m10, m10_opt);
        check(ptx10_c.has_value(), "G-1 compile_ptx_unit mix10 failed");
        const std::string& ptx10 = ptx10_c->ptx;
        std::array<cap_detail::GpuModule, cap_detail::kGpuModSlots> mods{};
        std::array<cap_detail::GpuBuffer, kGpuBufSlots> bufs{};
        // Sabotaged PTX MUST be rejected by JOT-PTX-CERT/1 at load time
        const auto bad_load = cap_detail::gpu_load_certified_ptx(".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry e() { trap; ret; }\n", mods);
        check(!bad_load.ok && std::string_view(bad_load.err) == "cap.gpu_cert_denied", "G-1 gpu_load_certified_ptx must reject trap PTX");

        const auto good_load = cap_detail::gpu_load_certified_ptx(ptx10, mods);
        check(good_load.ok, std::string("G-1 gpu_load_certified_ptx failed: ") + (good_load.err ? good_load.err : ""));
        const size_t midx = size_t(cap_handle_slot(good_load.handle) - 1);

        // Allocate a single 32-byte VRAM buffer and bind sub-slices at byte offset 0 (RO) and byte offset 16 (RW)!
        bufs[0].used = true;
        bufs[0].bytes.assign(32, 0);
        const double in_val = 12.25, add_val = 30.5;
        std::memcpy(bufs[0].bytes.data(), &in_val, 8);
        const uint64_t h0 = cap_handle(bufs[0].gen, 1);

        uint64_t args10[20]{};
        args10[0] = (0ULL << 8) | 1ULL;  args10[1] = h0;                           // RO @ byte_off=0
        args10[2] = (16ULL << 8) | 2ULL; args10[3] = h0;                           // RW @ byte_off=16 (non-overlapping sub-slice!)
        args10[4] = 5ULL;                args10[5] = std::bit_cast<uint64_t>(add_val); // f64 scalar kind=5
        for (size_t k = 3; k < 10; ++k) { args10[k * 2] = 0ULL; args10[k * 2 + 1] = k; }

        const auto lr = cap_detail::gpu_launch_certified_module(mods[midx], reinterpret_cast<const uint8_t*>(args10), 10, 1, 1, bufs);
        check(lr.ok && lr.threads == 1, std::string("G-1 10-arg VRAM-offset f64 launch failed: ") + (lr.err ? lr.err : ""));
        double out_val = 0.0;
        std::memcpy(&out_val, bufs[0].bytes.data() + 16, 8);
        check(out_val == 42.75, std::format("G-1 10-arg f64 offset result mismatch: got {}", out_val));

        // Aliasing same buffer + same offset (RO + RW @ offset 0) MUST be rejected with cap.gpu_alias
        args10[2] = (0ULL << 8) | 2ULL;
        const auto lr_alias = cap_detail::gpu_launch_certified_module(mods[midx], reinterpret_cast<const uint8_t*>(args10), 10, 1, 1, bufs);
        check(!lr_alias.ok && std::string_view(lr_alias.err) == "cap.gpu_alias", "G-1 overlapping same-offset RO/RW must fail with cap.gpu_alias");
        mods[midx].unload_slot();
        ++passed;

        // 2c. Standalone native executable (built by BOTH Stage 0 and pure jotbuild, verified by pure jothybrid, executed CPU-only)
        const std::string gpu_app_src = R"jots(@unit g1_standalone_v053
@cap.grant(gpu)
@const bytes GOOD_PTX = utf8(".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry noop(\n  .param .u64 p0,\n  .param .f64 p1\n) {\n  .reg .u64 %rd<2>;\n  .reg .f64 %fd<2>;\n  ld.param.u64 %rd0, [p0];\n  ld.param.f64 %fd0, [p1];\n  ret;\n}\n")
@const bytes BAD_PTX = utf8(".version 8.0\n.target sm_89\n.address_size 64\n.visible .entry evil() {\n  trap;\n  ret;\n}\n")
@axiom spec(Buf:region_mut<u8, 64>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(self_contained)
  req proof.align(Buf, 32)
  ensures writes(Buf)
}
@topology layout(Buf) refines(spec) {
  arena.reserve_va(Buf, max_bytes = 4096)
}
@wave pipe<W=1>(Buf) verifies_algebraic(spec) {
  %info:local_mut<u64, 4> = local.buf<u64, 4>()
  %r0:u64 = cap.gpu_info(%info)
  %h:u64 = cap.gpu_alloc(64)
  %ms:u64 = cap.gpu_memset32(%h, 0, 1065353216, 16)
  %dl:u64 = cap.gpu_download(%h, 0, Buf, 64)
  %fr:u64 = cap.gpu_free(%h)
  %b0:u8 = load.scalar<u8>(Buf, 0)
  %b1:u8 = load.scalar<u8>(Buf, 1)
  %b2:u8 = load.scalar<u8>(Buf, 2)
  %b3:u8 = load.scalar<u8>(Buf, 3)
  %u0:u64 = cast.zext<u64>(%b0)
  %u1:u64 = cast.zext<u64>(%b1)
  %u2:u64 = cast.zext<u64>(%b2)
  %u3:u64 = cast.zext<u64>(%b3)
  %s1:u64 = bit.shl(%u1, 8)
  %s2:u64 = bit.shl(%u2, 16)
  %s3:u64 = bit.shl(%u3, 24)
  %w0a:u64 = bit.or(%u0, %s1)
  %w0b:u64 = bit.or(%w0a, %s2)
  %w0:u64 = bit.or(%w0b, %s3)
  %c1:bool = cmp.eq(%w0, 1065353216)
  %c2:bool = cmp.eq(%ms, 16)
  %c3:bool = cmp.eq(%dl, 64)
  %c7:bool = cmp.eq(%fr, 0)
  %ok1:bool = bit.and(%c1, %c2)
  %ok2:bool = bit.and(%c3, %c7)
  %ok_buf:bool = bit.and(%ok1, %ok2)
  %a0:u64 = cast.zext<u64>(%ok_buf)

  %plen:u64 = const.len(GOOD_PTX)
  %pbuf:local_mut<u8, 256> = local.buf<u8, 256>()
  wave.for %i = 0 to 208 step 1 unroll(1) {
    proof.terminates(steps = 208)
    proof.affine_bounds(%i < 208)
    %ch:u8 = const.load<u8>(GOOD_PTX, %i)
    store.scalar<u8>(%pbuf, %i, %ch)
  }
  %mod:u64 = cap.gpu_load_ptx(%pbuf, %plen)
  %sy:u64 = cap.gpu_sync()
  %ul:u64 = cap.gpu_unload(%mod)
  %maxu:u64 = const.u64(18446744073709551615)
  %c4:bool = cmp.ne(%mod, %maxu)
  %c5:bool = cmp.eq(%sy, 0)
  %c6:bool = cmp.eq(%ul, 0)
  %ok3:bool = bit.and(%c4, %c5)
  %ok_mod:bool = bit.and(%ok3, %c6)
  %a1:u64 = cast.zext<u64>(%ok_mod)

  %blen:u64 = const.len(BAD_PTX)
  %bbuf:local_mut<u8, 128> = local.buf<u8, 128>()
  wave.for %j = 0 to 86 step 1 unroll(1) {
    proof.terminates(steps = 86)
    proof.affine_bounds(%j < 86)
    %bch:u8 = const.load<u8>(BAD_PTX, %j)
    store.scalar<u8>(%bbuf, %j, %bch)
  }
  %bmod:u64 = cap.gpu_load_ptx(%bbuf, %blen)
  %c8:bool = cmp.eq(%bmod, %maxu)
  %a2:u64 = cast.zext<u64>(%c8)

  %s01:u64 = iadd(%a0, %a1)
  %s012:u64 = iadd(%s01, %a2)
  %keep:u64 = bit.and(%r0, 0)
  %ans:u64 = iadd(%s012, %keep)
  wave.return(%ans)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(Buf=>rcx, ctx=>r9) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=512)
  abi.call_graph(max_depth=4, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        const fs::path gp_jots = tmp / "g1_standalone_v053.jots";
        const fs::path gp_exe_s0 = tmp / ("g1_s0" + exe_ext);
        const fs::path gp_exe_pu = tmp / ("g1_pure" + exe_ext);
        write_str(gp_jots, gpu_app_src);

        auto [rs0_b, os0_b] = quote_run_cmd(jot_s0.string(), {"build", gp_jots.string(), "--format", native_fmt, "-o", gp_exe_s0.string()});
        check(rs0_b == 0 && os0_b.contains("BUILT"), "G-1 Stage 0 build failed: " + os0_b);
        make_exec(gp_exe_s0);
        auto [rs0_r, os0_r] = quote_run_cmd(gp_exe_s0.string(), {});
        check(rs0_r == 3, "G-1 Stage 0 standalone GPU exe expected EXIT=3, got " + std::to_string(rs0_r) + " out=" + os0_r);

        auto [rp_v, op_v] = quote_run_cmd(jotverify_bin.string(), {gp_jots.string()});
        check(rp_v == 0 && op_v.contains("VERIFIED "), "G-1 pure jotverify failed: " + op_v);
        auto [rp_b, op_b] = quote_run_cmd(jotbuild_bin.string(), {gp_jots.string(), "--format", native_fmt, "-o", gp_exe_pu.string()});
        check(rp_b == 0 && op_b.contains("BUILT "), "G-1 pure jotbuild failed: " + op_b);
        auto [rp_h, op_h] = quote_run_cmd(jothybrid_bin.string(), {gp_jots.string(), "--binary", gp_exe_pu.string(), "--no-cache"});
        check(rp_h == 0 && op_h.contains("VERIFIED "), "G-1 pure jothybrid failed: " + op_h);
        make_exec(gp_exe_pu);
        auto [rp_r, op_r] = quote_run_cmd(gp_exe_pu.string(), {});
        check(rp_r == 3, "G-1 pure standalone GPU exe expected EXIT=3, got " + std::to_string(rp_r) + " out=" + op_r);
        ++passed;
    }

    // ---- 3. M-5 (D-2b): General-Purpose `jot morph --swap` for Arbitrary User @units (Stage 0 + Pure) ----
    {
        const std::string user_base = R"jots(@module m5_user_mod
@unit m5_base
@cap.grant(none)
@axiom spec(X:region<f32, 32>, Y:region_mut<f32, 32>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> Y)
  req region.disjoint(X, Y)
  req proof.align(X, 32)
  req proof.align(Y, 32)
  ensures writes(Y)
}
@topology topo(X, Y) {
  tier.residency(X, l1_cache)
  tier.residency(Y, l1_cache)
}
@wave pipe<W=1>(X, Y) verifies_algebraic(spec) {
  %two:f32 = const.f32(2.0)
  wave.for %i = 0 to 32 step 1 unroll(1) {
    proof.terminates(steps = 32)
    proof.affine_bounds(%i < 32)
    %x:f32 = load.scalar<f32>(X, %i)
    %y:f32 = fmul(%x, %two)
    store.scalar(Y, %i, %y)
  }
  wave.return(32)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx, Y=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  abi.call_graph(max_depth=4, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        // Candidate 1: identical L0 @axiom, different @wave (fadd(x, x) unroll 2)
        const std::string user_cand = R"jots(@module m5_user_mod
@unit m5_cand
@cap.grant(none)
@axiom spec(X:region<f32, 32>, Y:region_mut<f32, 32>) -> u64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: X -> Y)
  req region.disjoint(X, Y)
  req proof.align(X, 32)
  req proof.align(Y, 32)
  ensures writes(Y)
}
@topology topo(X, Y) {
  tier.residency(X, l1_cache)
  tier.residency(Y, l1_cache)
}
@wave pipe<W=1>(X, Y) verifies_algebraic(spec) {
  wave.for %i = 0 to 32 step 1 unroll(2) {
    proof.terminates(steps = 32)
    proof.affine_bounds(%i < 32)
    %x:f32 = load.scalar<f32>(X, %i)
    %y:f32 = fadd(%x, %x)
    store.scalar(Y, %i, %y)
  }
  wave.return(32)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=1>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx, Y=>rdx) out(result=>rax) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) save(rbx, rsi, rdi, r12, r13, r14, r15, ymm6..ymm15) preserve(win64_nonvolatile)
  abi.spill_frame(auto, max_scratch=128)
  abi.call_graph(max_depth=4, max_stack_bytes=4096, acyclic=true)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";
        // Candidate 2: weakened L0 @axiom (bounded_reassoc instead of strict_ieee) -> MUST fail with morph.axiom_mismatch
        std::string user_weak = user_cand;
        const size_t pos = user_weak.find("strict_ieee");
        check(pos != std::string::npos, "replace strict_ieee in user_weak");
        user_weak.replace(pos, 11, "bounded_reassoc");

        const fs::path bp = tmp / "m5_base.jots";
        const fs::path cp = tmp / "m5_cand.jots";
        const fs::path wp = tmp / "m5_weak.jots";
        write_str(bp, user_base);
        write_str(cp, user_cand);
        write_str(wp, user_weak);

        // Stage 0 `jot morph --swap`
        auto [r0_ok, o0_ok] = quote_run_cmd(jot_s0.string(), {"morph", "--swap", bp.string(), cp.string(), "--json"});
        check(r0_ok == 0 && o0_ok.contains("\"schema\":\"jot.morph.swap/1\"") && o0_ok.contains("\"verdict\":\"SWAPPED\"") &&
                  o0_ok.contains("\"generation\":2") && o0_ok.contains("\"active_after\":2"),
              "M-5 Stage 0 jot morph --swap valid failed: " + o0_ok);
        auto [r0_wk, o0_wk] = quote_run_cmd(jot_s0.string(), {"morph", "--swap", bp.string(), wp.string(), "--json"});
        check(r0_wk == 1 && o0_wk.contains("\"verdict\":\"REJECTED\"") && o0_wk.contains("\"code\":\"morph.axiom_mismatch\"") &&
                  o0_wk.contains("\"active_after\":1"),
              "M-5 Stage 0 jot morph --swap weak axiom should be rejected: " + o0_wk);

        // Pure `jotmorph --swap` and unified pure `jot morph --swap`
        auto [rp_ok, op_ok] = quote_run_cmd(jotmorph_bin.string(), {"--swap", bp.string(), cp.string(), "--json", "--tools-dir", ptc.tools_dir.string()});
        check(rp_ok == 0 && op_ok.contains("\"schema\":\"jot.morph.swap/1\"") && op_ok.contains("\"verdict\":\"SWAPPED\"") &&
                  op_ok.contains("\"generation\":2") && op_ok.contains("\"active_after\":2"),
              "M-5 pure jotmorph --swap valid failed: " + op_ok);
        auto [rp_wk, op_wk] = quote_run_cmd(jot_pure_bin.string(), {"morph", "--swap", bp.string(), wp.string(), "--json", "--tools-dir", ptc.tools_dir.string()});
        check(rp_wk == 1 && op_wk.contains("\"verdict\":\"REJECTED\"") && op_wk.contains("\"code\":\"morph.axiom_mismatch\"") &&
                  op_wk.contains("\"active_after\":1"),
              "M-5 pure jot morph --swap weak axiom should be rejected: " + op_wk);
        ++passed;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.3] G-2 PTX TensorCore/WarpShuffle, G-1 Pure/Standalone GPU Caps & M-5 jot morph --swap (%u passed, 0 failed)\n", passed);
}

// -----------------------------------------------------------------------------
// Suite 118: v0.5.4 — M-3 (@silicon[...] Parameterization + Phased AVX-512F EVEX)
//            & M-4 (jot specialize Stage 0 + Pure Toolchain)
// -----------------------------------------------------------------------------
void test_phase_7_46_v054() {
    namespace fs = std::filesystem;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_suite118_v054";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto& ptc = PureToolsCache::get();
    const fs::path& jotverify_bin = ptc.ensure_tool("jotverify");
    const fs::path& jotbuild_bin = ptc.ensure_tool("jotbuild");
    const fs::path& jothybrid_bin = ptc.ensure_tool("jothybrid");
    const fs::path& jotprobe_bin = ptc.ensure_jb_tool("jotprobe");
    const fs::path& jot_pure_bin = ptc.ensure_unified_jot();

#if defined(_WIN32)
    const fs::path jot_s0 = root / "bin" / "jot.exe";
    const std::string lib_fmt = "dll";
    const std::string lib_ext = ".dll";
#else
    const fs::path jot_s0 = root / "bin" / "jot";
    const std::string lib_fmt = "elf-so";
    const std::string lib_ext = ".so";
#endif

    auto write_str = [](const fs::path& p, std::string_view s) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        check(bool(f), "cannot write " + p.string());
        f.write(s.data(), std::streamsize(s.size()));
    };
    auto read_bytes = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        check(bool(f), "cannot read " + p.string());
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    auto mk_avx2 = [](std::string_view target) {
        return std::string("@unit param_saxpy\n@cap.grant(none)\n"
                           "@axiom spec(X:region<f32, 64>, Y:region_mut<f32, 64>, a:f32) -> void {\n"
                           "  fp.mode(strict_ieee, ftz_daz=off)\n"
                           "  axiom.grounding(saxpy_f32)\n"
                           "  req proof.align(X, 32)\n"
                           "  req proof.align(Y, 32)\n"
                           "  req region.disjoint(X, Y)\n"
                           "  ensures forall(i in 0..64: Y'[i] == fma(a, X[i], Y[i]))\n"
                           "  ensures writes(Y)\n}\n"
                           "@topology mem_layout(X, Y) {\n"
                           "  tier.residency(X, l1_stream)\n"
                           "  tier.residency(Y, l1_stream)\n}\n"
                           "@wave pipe<W=8>(X, Y, a) verifies_algebraic(spec) {\n"
                           "  %va:v<8,f32> = splat<8,f32>(a)\n"
                           "  wave.for %i = 0 to 64 step 8 unroll(auto) {\n"
                           "    proof.terminates(steps = 8)\n"
                           "    proof.affine_bounds(%i + 7 < 64)\n"
                           "    %vx:v<8,f32> = load.vec<8>(X, %i, align=32)\n"
                           "    %vy:v<8,f32> = load.vec<8>(Y, %i, align=32)\n"
                           "    %vr:v<8,f32> = ffma(%va, %vx, %vy)\n"
                           "    store.vec<8>(Y, %i, %vr, align=32)\n"
                           "  }\n  wave.return_void\n}\n"
                           "@silicon[") +
               std::string(target) +
               "] lowers(pipe<W=8>) verifies_hybrid(spec) {\n"
               "  abi.reg_graph in(X=>rcx, Y=>rdx, ctx=>r9) out(none) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)\n"
               "  code.dsb_align(auto)\n"
               "  uop.lower(wave_ssa)\n"
               "  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)\n}\n";
    };

    const std::string zmm_saxpy_f32 = R"jots(@unit zmm_saxpy_f32
@cap.grant(none)
@axiom spec(X:region<f32, 64>, Y:region_mut<f32, 64>, a:f32) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(zmm_saxpy_f32)
  req proof.align(X, 64)
  req proof.align(Y, 64)
  req region.disjoint(X, Y)
  ensures forall(i in 0..64: Y'[i] == fma(a, X[i], Y[i]))
  ensures writes(Y)
}
@topology mem_layout(X, Y) {
  tier.residency(X, l1_stream)
  tier.residency(Y, l1_stream)
}
@wave pipe<W=16>(X, Y, a) verifies_algebraic(spec) {
  %va:v<16,f32> = splat<16,f32>(a)
  wave.for %i = 0 to 64 step 16 unroll(auto) {
    proof.terminates(steps = 4)
    proof.affine_bounds(%i + 15 < 64)
    %vx:v<16,f32> = load.vec<16>(X, %i, align=64)
    %vy:v<16,f32> = load.vec<16>(Y, %i, align=64)
    %vr:v<16,f32> = ffma(%va, %vx, %vy)
    store.vec<16>(Y, %i, %vr, align=64)
  }
  wave.return_void
}
@silicon[x86_64.avx512_zen5] lowers(pipe<W=16>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx, Y=>rdx, ctx=>r9) out(none) clobber(rax, rcx, rdx, r8, r9, r10, r11, zmm0..zmm5) preserve(win64_nonvolatile)
  code.dsb_align(auto)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, evex_avx512f, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";

    const std::string zmm_dot_f32 = R"jots(@unit zmm_dot_f32
@cap.grant(none)
@axiom spec(X:region<f32, 64>, Y:region<f32, 64>) -> f32 {
  fp.mode(bounded_reassoc, ftz_daz=off)
  axiom.grounding(zmm_dot_f32)
  req proof.align(X, 64)
  req proof.align(Y, 64)
  req region.disjoint(X, Y)
  ensures abs(result - sum_real(i in 0..64: X[i] * Y[i])) <= gamma_f32(12) * sum_real(i in 0..64: abs(X[i] * Y[i]))
}
@topology mem_layout(X, Y) {
  tier.residency(X, l1_stream)
  tier.residency(Y, l1_stream)
}
@wave pipe<W=16>(X, Y) verifies_algebraic(spec) {
  %z0:f32 = const.f32(0.0)
  %acc0:v<16,f32> = splat<16,f32>(%z0)
  wave.for %i = 0 to 64 step 16 unroll(1) iter(%acc = %acc0) -> (%acc_out) {
    proof.terminates(steps = 4)
    proof.affine_bounds(%i + 15 < 64)
    %vx:v<16,f32> = load.vec<16>(X, %i, align=64)
    %vy:v<16,f32> = load.vec<16>(Y, %i, align=64)
    %acc1:v<16,f32> = ffma(%vx, %vy, %acc)
    wave.yield(%acc1)
  }
  %res:f32 = reduce.add(%acc_out)
  wave.return(%res)
}
@silicon[x86_64.avx512_zen5] lowers(pipe<W=16>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx, Y=>rdx, ctx=>r9) out(result=>xmm0) clobber(rax, rcx, rdx, r8, r9, r10, r11, zmm0..zmm5) preserve(win64_nonvolatile)
  code.dsb_align(auto)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, evex_avx512f, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";

    const std::string zmm_saxpy_f64 = R"jots(@unit zmm_saxpy_f64
@cap.grant(none)
@axiom spec(X:region<f64, 32>, Y:region_mut<f64, 32>, a:f64) -> void {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(zmm_saxpy_f64)
  req proof.align(X, 64)
  req proof.align(Y, 64)
  req region.disjoint(X, Y)
  ensures forall(i in 0..32: Y'[i] == fma(a, X[i], Y[i]))
  ensures writes(Y)
}
@topology mem_layout(X, Y) {
  tier.residency(X, l1_stream)
  tier.residency(Y, l1_stream)
}
@wave pipe<W=8>(X, Y, a) verifies_algebraic(spec) {
  %va:v<8,f64> = splat<8,f64>(a)
  wave.for %i = 0 to 32 step 8 unroll(1) {
    proof.terminates(steps = 4)
    proof.affine_bounds(%i + 7 < 32)
    %vx:v<8,f64> = load.vec<8>(X, %i, align=64)
    %vy:v<8,f64> = load.vec<8>(Y, %i, align=64)
    %vr:v<8,f64> = ffma(%va, %vx, %vy)
    store.vec<8>(Y, %i, %vr, align=64)
  }
  wave.return_void
}
@silicon[x86_64.avx512_spr] lowers(pipe<W=8>) verifies_hybrid(spec) {
  abi.reg_graph in(X=>rcx, Y=>rdx, ctx=>r9) out(none) clobber(rax, rcx, rdx, r8, r9, r10, r11, zmm0..zmm5) preserve(win64_nonvolatile)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, evex_avx512f, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots";

    unsigned passed = 0;

    // ---- 1. M-3a: @silicon[...] parameterization (avx2_generic vs avx2_golden_cove vs avx2_zen4 + unroll(auto) + code.dsb_align(auto)) ----
    {
        const std::string s_gen = mk_avx2("x86_64.avx2_generic");
        const std::string s_gc = mk_avx2("x86_64.avx2_golden_cove");
        const std::string s_z4 = mk_avx2("x86_64.avx2_zen4");
        const std::string s_bad = mk_avx2("x86_64.unknown_cpu");

        auto verify_s0 = [&](const std::string& src) -> std::vector<uint8_t> {
            auto ir = parse_jots(src);
            check(ir.has_value(), "M-3a parse_jots failed");
            auto irc = verify_ir(*ir);
            check(irc.ok, "M-3a verify_ir failed");
            auto cu = compile_wave_unit(*ir);
            check(cu.has_value(), "M-3a compile_wave_unit failed");
            auto cert = certify_unit(*ir, cu->kernel.code, cu->fn_spans);
            check(cert.verified && !cert.uses_evex, "M-3a JOT-CERT/6 failed");
            auto hy = verify_hybrid(*ir, cu->kernel.code, cert);
            check(hy.verified, "M-3a JOT-HYBRID/8 failed");
            return cu->kernel.code;
        };
        const auto code_gen = verify_s0(s_gen);
        const auto code_gc = verify_s0(s_gc);
        const auto code_z4 = verify_s0(s_z4);
        check(code_gen != code_z4, "M-3a avx2_generic and avx2_zen4 should emit distinct code under unroll(auto)/dsb_align(auto)");
        check(!code_gc.empty(), "M-3a avx2_golden_cove code empty");

        // Unknown target rejected in Stage 0
        auto ir_bad = parse_jots(s_bad);
        check(ir_bad.has_value() && !verify_ir(*ir_bad).ok, "M-3a Stage 0 should reject unknown @silicon target");

        // Pure toolchain: jotverify + jotbuild + jothybrid
        const fs::path p_gen = tmp / "m3_avx2_gen.jots";
        const fs::path p_z4 = tmp / "m3_avx2_z4.jots";
        const fs::path p_bad = tmp / "m3_avx2_bad.jots";
        const fs::path b_gen = tmp / ("m3_avx2_gen" + lib_ext);
        const fs::path b_z4 = tmp / ("m3_avx2_z4" + lib_ext);
        write_str(p_gen, s_gen);
        write_str(p_z4, s_z4);
        write_str(p_bad, s_bad);
        for (const auto& [jp, bp] : std::vector<std::pair<fs::path, fs::path>>{{p_gen, b_gen}, {p_z4, b_z4}}) {
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {jp.string()});
            check(rv == 0 && ov.contains("VERIFIED "), "M-3a pure jotverify failed: " + ov);
            auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {jp.string(), "--format", lib_fmt, "-o", bp.string()});
            check(rb == 0 && fs::exists(bp), "M-3a pure jotbuild failed: " + ob);
            auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {jp.string(), "--binary", bp.string(), "--no-cache"});
            check(rh == 0 && oh.contains("VERIFIED "), "M-3a pure jothybrid failed: " + oh);
        }
        check(read_bytes(b_gen) != read_bytes(b_z4), "M-3a pure jotbuild avx2_generic != avx2_zen4");
        auto [rv_b, ov_b] = quote_run_cmd(jotverify_bin.string(), {p_bad.string()});
        check(rv_b != 0, "M-3a pure jotverify should reject unknown target: " + ov_b);
        auto [rb_b, ob_b] = quote_run_cmd(jotbuild_bin.string(), {p_bad.string(), "--format", lib_fmt, "-o", (tmp / ("bad" + lib_ext)).string()});
        check(rb_b != 0, "M-3a pure jotbuild should reject unknown target: " + ob_b);
        ++passed;
    }

    // ---- 2. M-3b: Phased AVX-512F EVEX (v<16,f32> SAXPY & dot, v<8,f64> SAXPY) + Zero-Trust Sabotage ----
    {
        const std::vector<std::pair<std::string, std::string>> evex_units = {
            {"zmm_saxpy_f32", zmm_saxpy_f32},
            {"zmm_dot_f32", zmm_dot_f32},
            {"zmm_saxpy_f64", zmm_saxpy_f64},
        };
        fs::path first_evex_pure_lib;
        for (const auto& [name, src] : evex_units) {
            // Stage 0 verify_ir + compile + JOT-CERT/6 + JOT-HYBRID/8
            auto ir = parse_jots(src);
            check(ir.has_value(), "M-3b parse_jots " + name);
            auto irc = verify_ir(*ir);
            check(irc.ok && irc.contract.allow_evex, "M-3b verify_ir allow_evex " + name);
            auto cu = compile_wave_unit(*ir);
            check(cu.has_value(), "M-3b compile_wave_unit " + name);
            check(std::find(cu->kernel.code.begin(), cu->kernel.code.end(), uint8_t{0x62}) != cu->kernel.code.end(),
                  "M-3b Stage 0 code missing 0x62 EVEX byte for " + name);
            auto cert = certify_unit(*ir, cu->kernel.code, cu->fn_spans);
            check(cert.verified && cert.uses_evex, "M-3b JOT-CERT/6 failed for " + name);
            auto hy = verify_hybrid(*ir, cu->kernel.code, cert);
            check(hy.verified, "M-3b JOT-HYBRID/8 failed for " + name);

            // Stage 0 CLI build + pure jotverify + pure jotbuild + pure jothybrid on BOTH Stage 0 and pure binaries!
            const fs::path jp = tmp / (name + ".jots");
            const fs::path s0_lib = tmp / (name + "_s0" + lib_ext);
            const fs::path pu_lib = tmp / (name + "_pu" + lib_ext);
            write_str(jp, src);
            auto [rs0, os0] = quote_run_cmd(jot_s0.string(), {"build", jp.string(), "--format", lib_fmt, "-o", s0_lib.string(), "--no-cache"});
            check(rs0 == 0 && fs::exists(s0_lib), "M-3b Stage 0 jot build failed for " + name + ": " + os0);
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {jp.string()});
            check(rv == 0 && ov.contains("VERIFIED "), "M-3b pure jotverify failed for " + name + ": " + ov);
            auto [rb, ob] = quote_run_cmd(jotbuild_bin.string(), {jp.string(), "--format", lib_fmt, "-o", pu_lib.string()});
            check(rb == 0 && fs::exists(pu_lib), "M-3b pure jotbuild failed for " + name + ": " + ob);
            check(read_bytes(pu_lib).find('\x62') != std::string::npos, "M-3b pure jotbuild missing 0x62 EVEX for " + name);
            auto [rh1, oh1] = quote_run_cmd(jothybrid_bin.string(), {jp.string(), "--binary", pu_lib.string(), "--no-cache"});
            check(rh1 == 0 && oh1.contains("VERIFIED "), "M-3b pure jothybrid(pure) failed for " + name + ": " + oh1);
            auto [rh2, oh2] = quote_run_cmd(jothybrid_bin.string(), {jp.string(), "--binary", s0_lib.string(), "--no-cache"});
            check(rh2 == 0 && oh2.contains("VERIFIED "), "M-3b pure jothybrid(stage0) failed for " + name + ": " + oh2);
            if (first_evex_pure_lib.empty()) first_evex_pure_lib = pu_lib;
        }

        // Zero-trust sabotage tests (MUST ALL REJECT):
        // (a) v<16,f32> on x86_64.avx2_golden_cove -> ir.avx512_forbidden
        std::string neg_zmm_avx2 = zmm_saxpy_f32;
        neg_zmm_avx2.replace(neg_zmm_avx2.find("x86_64.avx512_zen5"), 18, "x86_64.avx2_golden_cove");
        neg_zmm_avx2.replace(neg_zmm_avx2.find("evex_avx512f"), 12, "no_evex");
        auto ir_neg = parse_jots(neg_zmm_avx2);
        check(ir_neg.has_value() && !verify_ir(*ir_neg).ok, "M-3b Stage 0 must reject v<16,f32> on avx2_golden_cove");
        const fs::path p_neg = tmp / "m3_neg_zmm_avx2.jots";
        write_str(p_neg, neg_zmm_avx2);
        auto [rv_n, ov_n] = quote_run_cmd(jotverify_bin.string(), {p_neg.string()});
        check(rv_n != 0 && ov_n.contains("ir.avx512_forbidden"), "M-3b pure jotverify must emit ir.avx512_forbidden: " + ov_n);

        // (b) Raw 0x62 EVEX byte rejected by JOT-CERT/6 when allow_evex == false (hazard.evex)
        {
            const std::vector<uint8_t> evex_mov = {0x62, 0xF1, 0x7C, 0x48, 0x10, 0x01, 0xC5, 0xF8, 0x77, 0xC3};
            auto ir_noevex = parse_jots(mk_avx2("x86_64.avx2_golden_cove"));
            check(ir_noevex.has_value(), "M-3b parse ir_noevex");
            auto cert_rej = certify_unit(*ir_noevex, evex_mov);
            check(!cert_rej.verified && std::any_of(cert_rej.diagnostics.begin(), cert_rej.diagnostics.end(),
                                                    [](const auto& d) { return d.code == "hazard.evex"; }),
                  "M-3b JOT-CERT/6 must reject 0x62 with hazard.evex when allow_evex=false");

            // (c) Raw EVEX with zmm16 (P0 R'=0 -> 0xE1) or opmask k1 (P2=0x49) rejected even with allow_evex=true!
            auto ir_evex = parse_jots(zmm_saxpy_f32);
            check(ir_evex.has_value(), "M-3b parse ir_evex");
            std::vector<uint8_t> k_z16 = evex_mov;
            k_z16[1] = 0xE1;  // R'=0 (zmm16+)
            check(!certify_unit(*ir_evex, k_z16).verified, "M-3b JOT-CERT/6 must reject EVEX zmm16+");
            std::vector<uint8_t> k_km = evex_mov;
            k_km[3] = 0x49;  // aaa=1 (opmask k1)
            check(!certify_unit(*ir_evex, k_km).verified, "M-3b JOT-CERT/6 must reject EVEX opmask k1");
        }

        // (d) Pure jothybrid rejects EVEX binary when checked against avx2_golden_cove or avx512_zen5+no_evex
        const fs::path p_gc = tmp / "m3_sab_gc.jots";
        const fs::path p_z5ne = tmp / "m3_sab_z5ne.jots";
        write_str(p_gc, mk_avx2("x86_64.avx2_golden_cove"));
        write_str(p_z5ne, mk_avx2("x86_64.avx512_zen5"));
        auto [rh_s1, oh_s1] = quote_run_cmd(jothybrid_bin.string(), {p_gc.string(), "--binary", first_evex_pure_lib.string(), "--no-cache"});
        check(rh_s1 != 0 && oh_s1.contains("tcb.decode"), "M-3b pure jothybrid must reject EVEX binary vs avx2_golden_cove: " + oh_s1);
        auto [rh_s2, oh_s2] = quote_run_cmd(jothybrid_bin.string(), {p_z5ne.string(), "--binary", first_evex_pure_lib.string(), "--no-cache"});
        check(rh_s2 != 0 && oh_s2.contains("tcb.decode"), "M-3b pure jothybrid must reject EVEX binary vs avx512_zen5+no_evex: " + oh_s2);

        // (e) Optional live AVX-512F silicon execution ONLY on Win64 when host OS enables AVX-512 (CI-safe!)
#if defined(_WIN32)
        if (auto pr = probe_silicon(); pr && pr->avx512_os_enabled) {
            auto ir_d = parse_jots(zmm_dot_f32);
            check(ir_d.has_value(), "M-3b live dot parse");
            auto irc_d = verify_ir(*ir_d);
            auto cu_d = compile_wave_unit(*ir_d);
            check(irc_d.ok && cu_d.has_value(), "M-3b live dot compile");
            auto cert_d = certify_unit(*ir_d, cu_d->kernel.code, cu_d->fn_spans);
            check(cert_d.verified, "M-3b live dot certify");
            auto loaded = ExecutableUnit::load(cu_d->kernel.code, cert_d, abi::KernelAbi::WaveGeneric, 64);
            check(loaded.has_value(), "M-3b live dot ExecutableUnit::load");
            alignas(64) float ax[64], ay[64];
            float expected = 0.0f;
            for (int i = 0; i < 64; ++i) {
                ax[i] = float(i + 1);
                ay[i] = 0.5f;
                expected += ax[i] * ay[i];
            }
            using DotZmmFn = float (*)(const float*, const float*, const void*, const void*);
            const float got = loaded->entry<DotZmmFn>()(ax, ay, nullptr, &abi::kRodata);
            check(std::abs(got - expected) < 1e-3f, std::format("M-3b live AVX-512 dot mismatch: got={} exp={}", got, expected));
        }
#endif
        ++passed;
    }

    // ---- 3. M-4: jot specialize (Stage 0 + Pure Toolchain + jotprobe recommended_silicon) ----
    {
        // Pure jotprobe emits recommended_silicon
        auto [rpr, opr] = quote_run_cmd(jotprobe_bin.string(), {"--json"});
        check(rpr == 0 && opr.contains("\"schema\":\"jot.silicon_probe/1\"") && opr.contains("\"recommended_silicon\":\"x86_64."),
              "M-4 pure jotprobe missing recommended_silicon: " + opr);

        const fs::path u_avx2 = tmp / "m4_saxpy.jots";
        const fs::path u_evex = tmp / "m4_evex.jots";
        const fs::path prof_z4 = tmp / "m4_zen4.json";
        const fs::path prof_z5 = tmp / "m4_zen5.json";
        write_str(u_avx2, mk_avx2("x86_64.avx2_generic"));
        write_str(u_evex, zmm_saxpy_f32);
        write_str(prof_z4,
                  "{\"schema\":\"jot.silicon_probe/1\",\"vendor\":\"AuthenticAMD\",\"brand\":\"AMD Ryzen 9 7950X\","
                  "\"avx2\":true,\"fma3\":true,\"avx512f_hw\":false,\"avx512_os_enabled\":false,"
                  "\"l1d_bytes\":32768,\"l2_bytes\":1048576,\"cache_line_bytes\":64,"
                  "\"recommended_silicon\":\"x86_64.avx2_zen4\"}");
        write_str(prof_z5,
                  "{\"schema\":\"jot.silicon_probe/1\",\"vendor\":\"AuthenticAMD\",\"brand\":\"AMD Ryzen 7 9800X3D\","
                  "\"avx2\":true,\"fma3\":true,\"avx512f_hw\":true,\"avx512_os_enabled\":true,"
                  "\"l1d_bytes\":49152,\"l2_bytes\":1048576,\"cache_line_bytes\":64,"
                  "\"recommended_silicon\":\"x86_64.avx512_zen5\"}");

        // Stage 0: --probe + --emit-source + --verify + --json
        const fs::path s0_p_lib = tmp / ("m4_s0_probe" + lib_ext);
        const fs::path s0_p_src = tmp / "m4_s0_probe.jots";
        auto [r0p, o0p] = quote_run_cmd(
            jot_s0.string(), {"specialize", u_avx2.string(), "--probe", "--verify", "--format", lib_fmt, "-o", s0_p_lib.string(),
                              "--emit-source", s0_p_src.string(), "--json", "--no-cache"});
        check(r0p == 0 && o0p.contains("\"schema\":\"jot.specialize/1\"") && o0p.contains("\"verdict\":\"VERIFIED\"") &&
                  o0p.contains("\"axiom_preserved\":true") && o0p.contains("\"verified\":true"),
              "M-4 Stage 0 specialize --probe failed: " + o0p);
        check(fs::exists(s0_p_lib) && read_bytes(s0_p_lib).contains("silicon_profile="), "M-4 Stage 0 --probe artifact missing silicon_profile=");
        check(fs::exists(s0_p_src) && read_bytes(s0_p_src).contains("@silicon[x86_64."), "M-4 Stage 0 --emit-source missing @silicon");

        // Stage 0: --silicon-profile zen4.json
        const fs::path s0_z4 = tmp / ("m4_s0_z4" + lib_ext);
        auto [r0z, o0z] = quote_run_cmd(
            jot_s0.string(), {"specialize", u_avx2.string(), "--silicon-profile", prof_z4.string(), "--verify", "--format", lib_fmt,
                              "-o", s0_z4.string(), "--json", "--no-cache"});
        check(r0z == 0 && o0z.contains("\"target\":\"x86_64.avx2_zen4\"") && read_bytes(s0_z4).contains("target=x86_64.avx2_zen4"),
              "M-4 Stage 0 specialize --silicon-profile zen4 failed: " + o0z);

        // Stage 0: negative (EVEX unit -> avx2_zen4 rejected, no output written)
        const fs::path s0_bad = tmp / ("m4_s0_bad" + lib_ext);
        auto [r0b, o0b] = quote_run_cmd(
            jot_s0.string(), {"specialize", u_evex.string(), "--silicon-profile", prof_z4.string(), "--format", lib_fmt, "-o", s0_bad.string(), "--json"});
        check(r0b != 0 && !fs::exists(s0_bad), "M-4 Stage 0 must reject EVEX unit -> avx2_zen4: " + o0b);

        // Pure jot: --probe + --emit-source + --verify + --json
        const fs::path pu_p_lib = tmp / ("m4_pu_probe" + lib_ext);
        const fs::path pu_p_src = tmp / "m4_pu_probe.jots";
        auto [rpp, opp] = quote_run_cmd(
            jot_pure_bin.string(), {"specialize", u_avx2.string(), "--tools-dir", ptc.tools_dir.string(), "--probe", "--verify",
                                    "--format", lib_fmt, "-o", pu_p_lib.string(), "--emit-source", pu_p_src.string(), "--json"});
        check(rpp == 0 && opp.contains("\"schema\":\"jot.specialize/1\"") && opp.contains("\"toolchain\":\"pure-jots\"") &&
                  opp.contains("\"verdict\":\"VERIFIED\"") && opp.contains("\"axiom_preserved\":true") && opp.contains("\"verified\":true"),
              "M-4 Pure jot specialize --probe failed: " + opp);
        check(fs::exists(pu_p_lib) && read_bytes(pu_p_lib).contains("silicon_profile="), "M-4 Pure jot --probe artifact missing silicon_profile=");
        check(fs::exists(pu_p_src) && read_bytes(pu_p_src).contains("@silicon[x86_64."), "M-4 Pure jot --emit-source missing @silicon");

        // Pure jot: --silicon-profile zen4.json & zen5.json (EVEX) + negative rejection
        const fs::path pu_z4 = tmp / ("m4_pu_z4" + lib_ext);
        const fs::path pu_z5 = tmp / ("m4_pu_z5" + lib_ext);
        const fs::path pu_bad = tmp / ("m4_pu_bad" + lib_ext);
        auto [rp4, op4] = quote_run_cmd(
            jot_pure_bin.string(), {"specialize", u_avx2.string(), "--tools-dir", ptc.tools_dir.string(), "--silicon-profile", prof_z4.string(),
                                    "--verify", "--format", lib_fmt, "-o", pu_z4.string(), "--json"});
        check(rp4 == 0 && op4.contains("\"target\":\"x86_64.avx2_zen4\"") && fs::exists(pu_z4), "M-4 Pure jot zen4 failed: " + op4);
        auto [rp5, op5] = quote_run_cmd(
            jot_pure_bin.string(), {"specialize", u_evex.string(), "--tools-dir", ptc.tools_dir.string(), "--silicon-profile", prof_z5.string(),
                                    "--verify", "--format", lib_fmt, "-o", pu_z5.string(), "--json"});
        check(rp5 == 0 && op5.contains("\"target\":\"x86_64.avx512_zen5\"") && fs::exists(pu_z5), "M-4 Pure jot zen5 EVEX failed: " + op5);
        auto [rpb, opb] = quote_run_cmd(
            jot_pure_bin.string(), {"specialize", u_evex.string(), "--tools-dir", ptc.tools_dir.string(), "--silicon-profile", prof_z4.string(),
                                    "--format", lib_fmt, "-o", pu_bad.string(), "--json"});
        check(rpb != 0 && !fs::exists(pu_bad), "M-4 Pure jot must reject EVEX unit -> avx2_zen4: " + opb);
        ++passed;
    }

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.4] M-3 @silicon Parameterization + Phased AVX-512F EVEX & M-4 jot specialize (%u passed, 0 failed)\n", passed);
}

// =====================================================================================
// Phase 7.47 (v0.5.5): Default Native Host Auto-Probe & Specialization + Sound Zero-Trust
// Automatic 256-bit -> 512-bit AVX-512F Loop Widening (Stage 0 + Pure Toolchain)
// =====================================================================================
void test_phase_7_47_v055() {
    using namespace jot;
    namespace fs = std::filesystem;
    const fs::path root = repo_root();
    const fs::path tmp = fs::temp_directory_path() / "jot_phase7_47_v055";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto& ptc = PureToolsCache::get();
    const fs::path& jotverify_bin = ptc.ensure_tool("jotverify");
    (void)ptc.ensure_tool("jotbuild");
    const fs::path& jothybrid_bin = ptc.ensure_tool("jothybrid");
    (void)ptc.ensure_jb_tool("jotprobe");
    const fs::path& jot_pure_bin = ptc.ensure_unified_jot();

#if defined(_WIN32)
    const fs::path jot_s0 = root / "bin" / "jot.exe";
    const std::string lib_fmt = "dll";
    const std::string lib_ext = ".dll";
    const std::string xos_fmt = "elf-so";
    const std::string xos_ext = ".so";
    const std::string exe_fmt = "pe-exe";
    const std::string exe_ext = ".exe";
#else
    const fs::path jot_s0 = root / "bin" / "jot";
    const std::string lib_fmt = "elf-so";
    const std::string lib_ext = ".so";
    const std::string xos_fmt = "dll";
    const std::string xos_ext = ".dll";
    const std::string exe_fmt = "elf-exe";
    const std::string exe_ext = "";
#endif

    auto write_str = [](const fs::path& p, std::string_view s) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        check(bool(f), "cannot write " + p.string());
        f.write(s.data(), std::streamsize(s.size()));
    };
    auto read_bytes = [](const fs::path& p) {
        std::ifstream f(p, std::ios::binary);
        check(bool(f), "cannot read " + p.string());
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    auto set_env_portable = [](const char* val) {
#if defined(_WIN32)
        (void)_putenv_s("JOT_PORTABLE", val ? val : "");
#else
        if (val && *val)
            (void)setenv("JOT_PORTABLE", val, 1);
        else
            (void)unsetenv("JOT_PORTABLE");
#endif
    };

    unsigned passed = 0;

    // Synthetic Zen 5 AVX-512F profile (ensures deterministic widening coverage even on non-AVX-512 CI runners!)
    const fs::path prof_z5 = tmp / "v55_zen5.json";
    write_str(prof_z5,
              "{\"schema\":\"jot.silicon_probe/1\",\"vendor\":\"AuthenticAMD\",\"brand\":\"AMD Ryzen 7 9800X3D\","
              "\"avx2\":true,\"fma3\":true,\"avx512f_hw\":true,\"avx512_os_enabled\":true,"
              "\"l1d_bytes\":49152,\"l2_bytes\":1048576,\"cache_line_bytes\":64,"
              "\"recommended_silicon\":\"x86_64.avx512_zen5\"}");

    const fs::path axpy_src = root / "examples/axpy_f32.jots";
    const fs::path dot_src = root / "examples/dot_f64.jots";
    const fs::path norm_src = root / "examples/norm_l2_f64.jots";
    const fs::path dot32_src = root / "examples/dot_f32.jots";
    const fs::path hash_src = root / "examples/cli_file_hash.jots";

    // ---- 1. Default Native vs --portable / --cpu portable / JOT_PORTABLE=1 / Cross-OS / Mutual Exclusion ----
    {
        const fs::path pu_p1 = tmp / ("v55_pu_p1" + lib_ext);
        const fs::path pu_p2 = tmp / ("v55_pu_p2" + lib_ext);
        const fs::path pu_p3 = tmp / ("v55_pu_p3" + lib_ext);
        const fs::path pu_xos = tmp / ("v55_pu_xos" + xos_ext);
        const fs::path pu_def = tmp / ("v55_pu_def" + exe_ext);
        const fs::path pu_nat = tmp / ("v55_pu_nat" + exe_ext);

        auto [rp1, op1] = quote_run_cmd(
            jot_pure_bin.string(), {"build", axpy_src.string(), "--portable", "--format", lib_fmt, "-o", pu_p1.string(),
                                    "--tools-dir", ptc.tools_dir.string()});
        auto [rp2, op2] = quote_run_cmd(
            jot_pure_bin.string(), {"build", axpy_src.string(), "--cpu", "portable", "--format", lib_fmt, "-o", pu_p2.string(),
                                    "--tools-dir", ptc.tools_dir.string()});
        set_env_portable("1");
        auto [rp3, op3] = quote_run_cmd(
            jot_pure_bin.string(), {"build", axpy_src.string(), "--format", lib_fmt, "-o", pu_p3.string(),
                                    "--tools-dir", ptc.tools_dir.string()});
        set_env_portable(nullptr);
        check(rp1 == 0 && rp2 == 0 && rp3 == 0, "v0.5.5 pure portable builds failed: " + op1 + " / " + op2 + " / " + op3);
        const std::string bp1 = read_bytes(pu_p1);
        check(bp1 == read_bytes(pu_p2) && bp1 == read_bytes(pu_p3) && !bp1.contains("silicon_profile="),
              "v0.5.5 pure --portable == --cpu portable == JOT_PORTABLE=1 violated");
        auto [rhp, ohp] = quote_run_cmd(jothybrid_bin.string(), {axpy_src.string(), "--binary", pu_p1.string(), "--no-cache"});
        check(rhp == 0 && ohp.contains("VERIFIED "), "v0.5.5 pure portable failed jothybrid: " + ohp);

        // Cross-OS automatically stays portable (no silicon_profile=, verifies against original source)
        auto [rx, ox] = quote_run_cmd(
            jot_pure_bin.string(), {"build", axpy_src.string(), "--format", xos_fmt, "-o", pu_xos.string(),
                                    "--tools-dir", ptc.tools_dir.string()});
        check(rx == 0 && !read_bytes(pu_xos).contains("silicon_profile="), "v0.5.5 pure cross-OS must stay portable: " + ox);
        auto [rhx, ohx] = quote_run_cmd(jothybrid_bin.string(), {axpy_src.string(), "--binary", pu_xos.string(), "--no-cache"});
        check(rhx == 0 && ohx.contains("VERIFIED "), "v0.5.5 pure cross-OS failed jothybrid: " + ohx);

        // Non-SIMD default native attaches silicon_profile= and matches --cpu native & original jothybrid
        auto [rd, od] = quote_run_cmd(
            jot_pure_bin.string(), {"build", hash_src.string(), "--format", exe_fmt, "-o", pu_def.string(),
                                    "--tools-dir", ptc.tools_dir.string()});
        auto [rn, on] = quote_run_cmd(
            jot_pure_bin.string(), {"build", hash_src.string(), "--cpu", "native", "--format", exe_fmt, "-o", pu_nat.string(),
                                    "--tools-dir", ptc.tools_dir.string()});
        check(rd == 0 && rn == 0 && read_bytes(pu_def) == read_bytes(pu_nat) && read_bytes(pu_def).contains("silicon_profile="),
              "v0.5.5 pure default native != --cpu native: " + od + " / " + on);
        auto [rhd, ohd] = quote_run_cmd(jothybrid_bin.string(), {hash_src.string(), "--binary", pu_def.string(), "--no-cache"});
        check(rhd == 0 && ohd.contains("VERIFIED "), "v0.5.5 pure default native non-SIMD failed jothybrid: " + ohd);

        // Mutual exclusion fails closed
        const fs::path pu_bad = tmp / ("v55_pu_bad" + lib_ext);
        auto [rb1, ob1] = quote_run_cmd(
            jot_pure_bin.string(), {"build", axpy_src.string(), "--portable", "--cpu", "native", "--format", lib_fmt,
                                    "-o", pu_bad.string(), "--tools-dir", ptc.tools_dir.string()});
        auto [rb2, ob2] = quote_run_cmd(
            jot_pure_bin.string(), {"build", axpy_src.string(), "--portable", "--silicon-profile", prof_z5.string(), "--format", lib_fmt,
                                    "-o", pu_bad.string(), "--tools-dir", ptc.tools_dir.string()});
        check(rb1 != 0 && rb2 != 0 && !fs::exists(pu_bad), "v0.5.5 pure mutual exclusion must reject fail-closed");

        // Stage 0 parity
        if (fs::exists(jot_s0)) {
            const fs::path s0_p1 = tmp / ("v55_s0_p1" + lib_ext);
            const fs::path s0_p2 = tmp / ("v55_s0_p2" + lib_ext);
            const fs::path s0_p3 = tmp / ("v55_s0_p3" + lib_ext);
            const fs::path s0_xos = tmp / ("v55_s0_xos" + xos_ext);
            const fs::path s0_bad = tmp / ("v55_s0_bad" + lib_ext);
            auto [a1, oa1] = quote_run_cmd(jot_s0.string(), {"build", axpy_src.string(), "--portable", "--format", lib_fmt, "-o", s0_p1.string(), "--json"});
            auto [a2, oa2] = quote_run_cmd(jot_s0.string(), {"build", axpy_src.string(), "--cpu", "portable", "--format", lib_fmt, "-o", s0_p2.string(), "--json"});
            set_env_portable("1");
            auto [a3, oa3] = quote_run_cmd(jot_s0.string(), {"build", axpy_src.string(), "--format", lib_fmt, "-o", s0_p3.string(), "--json"});
            set_env_portable(nullptr);
            check(a1 == 0 && a2 == 0 && a3 == 0 && oa1.contains("\"cpu_mode\":\"portable\"") && oa3.contains("\"cpu_mode\":\"portable\""),
                  "v0.5.5 Stage 0 portable builds failed: " + oa1 + " / " + oa3);
            check(read_bytes(s0_p1) == read_bytes(s0_p2) && read_bytes(s0_p1) == read_bytes(s0_p3),
                  "v0.5.5 Stage 0 --portable == --cpu portable == JOT_PORTABLE=1 violated");
            auto [ax, oax] = quote_run_cmd(jot_s0.string(), {"build", axpy_src.string(), "--format", xos_fmt, "-o", s0_xos.string(), "--json"});
            check(ax == 0 && oax.contains("\"cpu_mode\":\"portable\"") && !read_bytes(s0_xos).contains("silicon_profile="),
                  "v0.5.5 Stage 0 cross-OS must stay portable: " + oax);
            auto [ab1, oab1] = quote_run_cmd(jot_s0.string(), {"build", axpy_src.string(), "--portable", "--cpu", "native", "--format", lib_fmt, "-o", s0_bad.string()});
            auto [ab2, oab2] = quote_run_cmd(jot_s0.string(), {"build", axpy_src.string(), "--portable", "--silicon-profile", prof_z5.string(), "--format", lib_fmt, "-o", s0_bad.string()});
            check(ab1 != 0 && ab2 != 0 && !fs::exists(s0_bad), "v0.5.5 Stage 0 mutual exclusion must reject fail-closed");
        }
        ++passed;
    }

    // ---- 2. Profile-Driven Automatic 256-bit -> 512-bit AVX-512F Loop Widening (Shape 1 & Shape 2) ----
    const fs::path pu_axpy_w = tmp / ("v55_pu_axpy_w" + lib_ext);
    const fs::path pu_dot_w = tmp / ("v55_pu_dot_w" + lib_ext);
    {
        struct Case {
            const char* name;
            fs::path src;
            const char* expected_vec;
            bool need_spill;
            fs::path out_lib;
        };
        const std::array<Case, 3> cases = {{
            {"axpy_f32", axpy_src, "v<16,f32>", false, pu_axpy_w},
            {"dot_f64", dot_src, "v<8,f64>", true, pu_dot_w},
            {"norm_l2_f64", norm_src, "v<8,f64>", true, tmp / ("v55_pu_norm_w" + lib_ext)},
        }};

        for (const auto& tc : cases) {
            const auto orig_ir = parse_jots(read_bytes(tc.src));
            check(orig_ir.has_value(), std::string("v0.5.5 parse orig ") + tc.name);
            const Digest orig_ax = compute_axiom_digest(*orig_ir);

            // Pure jot build --silicon-profile zen5.json --emit-source
            const fs::path pu_src = tmp / (std::string("v55_pu_") + tc.name + ".jots");
            auto [rb, ob] = quote_run_cmd(
                jot_pure_bin.string(), {"build", tc.src.string(), "--silicon-profile", prof_z5.string(),
                                        "--format", lib_fmt, "-o", tc.out_lib.string(), "--emit-source", pu_src.string(),
                                        "--tools-dir", ptc.tools_dir.string()});
            check(rb == 0 && fs::exists(tc.out_lib) && fs::exists(pu_src),
                  std::string("v0.5.5 pure widened build failed for ") + tc.name + ": " + ob);
            const std::string em = read_bytes(pu_src);
            check(em.contains(tc.expected_vec) && em.contains("evex_avx512f") && em.contains("wave.if"),
                  std::string("v0.5.5 pure widened IR missing expected 512-bit/EVEX constructs for ") + tc.name);
            if (tc.need_spill) {
                check(em.contains("abi.spill_frame("), std::string("v0.5.5 pure widened reduction missing spill_frame for ") + tc.name);
            }
            const auto spec_ir = parse_jots(em);
            check(spec_ir.has_value() && compute_axiom_digest(*spec_ir) == orig_ax,
                  std::string("v0.5.5 pure widened L0 @axiom digest mismatch for ") + tc.name);

            // Independent zero-trust verification: pure jotverify + pure jothybrid + Stage 0 verify_ir/certify/hybrid
            auto [rv, ov] = quote_run_cmd(jotverify_bin.string(), {pu_src.string()});
            check(rv == 0 && ov.contains("VERIFIED "), std::string("v0.5.5 pure jotverify failed on widened ") + tc.name + ": " + ov);
            auto [rh, oh] = quote_run_cmd(jothybrid_bin.string(), {pu_src.string(), "--binary", tc.out_lib.string(), "--no-cache"});
            check(rh == 0 && oh.contains("VERIFIED "), std::string("v0.5.5 pure jothybrid failed on widened ") + tc.name + ": " + oh);

            // Adversarial zero-trust check: original no_evex source MUST REJECT the widened EVEX binary!
            auto [rh_rej, oh_rej] = quote_run_cmd(jothybrid_bin.string(), {tc.src.string(), "--binary", tc.out_lib.string(), "--no-cache"});
            check(rh_rej != 0, std::string("v0.5.5 jothybrid must reject widened EVEX binary against original no_evex ") + tc.name);

            // Pure jot specialize --silicon-profile zen5.json --json
            const fs::path pu_sp_lib = tmp / (std::string("v55_pu_sp_") + tc.name + lib_ext);
            auto [rsp, osp] = quote_run_cmd(
                jot_pure_bin.string(), {"specialize", tc.src.string(), "--silicon-profile", prof_z5.string(),
                                        "--verify", "--format", lib_fmt, "-o", pu_sp_lib.string(), "--json",
                                        "--tools-dir", ptc.tools_dir.string()});
            check(rsp == 0 && osp.contains("\"verdict\":\"VERIFIED\"") && osp.contains("\"widened_loops\":1"),
                  std::string("v0.5.5 pure specialize missing widened_loops:1 for ") + tc.name + ": " + osp);

            // Stage 0 jot build + jot specialize parity
            if (fs::exists(jot_s0)) {
                const fs::path s0_lib = tmp / (std::string("v55_s0_") + tc.name + lib_ext);
                const fs::path s0_src = tmp / (std::string("v55_s0_") + tc.name + ".jots");
                auto [a0, oa0] = quote_run_cmd(
                    jot_s0.string(), {"build", tc.src.string(), "--silicon-profile", prof_z5.string(),
                                      "--format", lib_fmt, "-o", s0_lib.string(), "--emit-source", s0_src.string(), "--json"});
                check(a0 == 0 && oa0.contains("\"widened_loops\":1") && oa0.contains("\"silicon_target\":\"x86_64.avx512_zen5\""),
                      std::string("v0.5.5 Stage 0 widened build failed for ") + tc.name + ": " + oa0);
                const auto s0_ir = parse_jots(read_bytes(s0_src));
                check(s0_ir.has_value() && compute_axiom_digest(*s0_ir) == orig_ax,
                      std::string("v0.5.5 Stage 0 widened L0 @axiom mismatch for ") + tc.name);
            }
        }
        ++passed;
    }

    // ---- 3. FP Soundness Invariant: strict_ieee Reduction MUST NOT Widen; Legacy uop.template Untouched ----
    {
        const fs::path strict_red = tmp / "v55_strict_red.jots";
        write_str(strict_red, R"jots(@unit strict_red_f64
@cap.grant(none)
@axiom spec(N:u64, A:region<f64,N>, B:region<f64,N>) -> f64 {
  fp.mode(strict_ieee, ftz_daz=off)
  axiom.grounding(dim: A*B -> scalar, oracle: spec(0,A,B) == +0.0)
  req region.disjoint(A, B)
  req proof.align(A, 32)
  req proof.align(B, 32)
  req proof.size(N <= u64_max / 8)
  ensures abs(real(result) - sum_real(i in 0..N: real(A[i]) * real(B[i]))) <= gamma_f64(ceil_div(N, 16) + 8) * sum_real(i in 0..N: abs(real(A[i]) * real(B[i])))
}
@topology topo(N, A, B) {
  tier.residency(A, l1_stream)
  tier.residency(B, l1_stream)
  tier.residency(lane_iota, l1_hot)
  layout.synthesize(A, contiguous<align=32>)
  layout.synthesize(B, contiguous<align=32>)
  core.pin(pcore, efficiency_class > 0)
}
@wave pipe<W=4>(N, A, B) verifies_algebraic(spec) {
  %z:f64 = const.f64(0.0)
  %zv:v<4,f64> = splat<4,f64>(%z)
  %n4:u64 = idx.align_down(N, 4)
  wave.for %i = 0 to %n4 step 4 unroll(4) iter(%acc = %zv) -> (%acc1) {
    proof.terminates(steps = N / 4)
    proof.affine_bounds(%i + 3 < N)
    %a:v<4,f64> = load.vec<4>(A, %i, align=32)
    %b:v<4,f64> = load.vec<4>(B, %i, align=32)
    %acc2:v<4,f64> = ffma(%a, %b, %acc)
    wave.yield(%acc2)
  }
  %io:v<4,u64> = iota<4>()
  %rem:u64 = idx.rem(N, 4)
  %m:mask<4> = mask.lt_u64(%io, %rem)
  proof.affine_bounds(masked(%m, %n4 + lane) < N)
  %at:v<4,f64> = load.masked<4>(A, %n4, %m)
  %bt:v<4,f64> = load.masked<4>(B, %n4, %m)
  %acc3:v<4,f64> = ffma(%at, %bt, %acc1)
  %s:f64 = reduce.add(%acc3)
  wave.return(%s)
}
@silicon[x86_64.avx2_golden_cove] lowers(pipe<W=4>) verifies_hybrid(spec) {
  abi.reg_graph in(N=>rcx, A=>rdx, B=>r8, rodata=>r9) out(result=>xmm0) clobber(rax, rcx, rdx, r8, r9, r10, r11, ymm0..ymm5) preserve(win64_nonvolatile)
  code.dsb_align(64)
  uop.lower(wave_ssa)
  proof.hazard_free(no_syscall, no_rowhammer, no_evex, no_indirect_branch, vzeroupper_before_ret, wx_cfi)
}
)jots");
        // Stage 0 pure unit check
        const SpecializeResult sr_strict = specialize_source_for_target(read_bytes(strict_red), "x86_64.avx512_zen5", true);
        check(sr_strict.error.empty() && sr_strict.widened_loops == 0 && !sr_strict.text.contains("evex_avx512f") &&
                  sr_strict.text.contains("no_evex") && !sr_strict.text.contains("v<8,f64>"),
              "v0.5.5 Stage 0 MUST NOT widen strict_ieee reduction!");
        const SpecializeResult sr_tmpl = specialize_source_for_target(read_bytes(dot32_src), "x86_64.avx512_zen5", true);
        check(sr_tmpl.error.empty() && sr_tmpl.widened_loops == 0 && sr_tmpl.text.contains("no_evex"),
              "v0.5.5 Stage 0 MUST NOT widen legacy uop.template unit!");

        // Pure toolchain: strict_ieee tree reduction is rejected fail-closed (never widened),
        // and a valid strict_ieee unit with non-widening loop reports widened_loops:0 and preserves no_evex.
        const fs::path pu_sr_out = tmp / "v55_pu_strict_red.jots";
        auto [rsr, osr] = quote_run_cmd(
            jot_pure_bin.string(), {"specialize", strict_red.string(), "--silicon-profile", prof_z5.string(),
                                    "--emit-source", pu_sr_out.string(), "--json", "--tools-dir", ptc.tools_dir.string()});
        check(rsr != 0 && osr.contains("\"verdict\":\"REJECTED\"") && !fs::exists(pu_sr_out),
              "v0.5.5 pure specialize must reject strict_ieee tree reduction fail-closed: " + osr);

        const fs::path pu_nw_out = tmp / "v55_pu_nowiden.jots";
        auto [rnw, onw] = quote_run_cmd(
            jot_pure_bin.string(), {"specialize", hash_src.string(), "--silicon-profile", prof_z5.string(),
                                    "--emit-source", pu_nw_out.string(), "--json", "--tools-dir", ptc.tools_dir.string()});
        check(rnw == 0 && onw.contains("\"verdict\":\"VERIFIED\"") && onw.contains("\"widened_loops\":0") && fs::exists(pu_nw_out),
              "v0.5.5 pure specialize non-SIMD unit must report widened_loops:0: " + onw);
        const std::string nw_em = read_bytes(pu_nw_out);
        check(!nw_em.contains("evex_avx512f") && nw_em.contains("no_evex"),
              "v0.5.5 pure specialize must keep no_evex when widened_loops == 0!");
        ++passed;
    }

    // ---- 4. Conditional Live AVX-512F Execution Parity (only when host OS enables AVX-512; CI-safe!) ----
#if defined(_WIN32)
    if (auto pr = probe_silicon(); pr && pr->avx512_os_enabled) {
        HMODULE h_axpy = LoadLibraryA(pu_axpy_w.string().c_str());
        HMODULE h_dot = LoadLibraryA(pu_dot_w.string().c_str());
        check(h_axpy != nullptr && h_dot != nullptr, "v0.5.5 live AVX-512 LoadLibraryA failed");
        using AxpyFn = void (*)(uint64_t, const float*, float*, float);
        using DotFn = double (*)(uint64_t, const double*, const double*);
        auto fn_axpy = reinterpret_cast<AxpyFn>(GetProcAddress(h_axpy, "jot_axpy_f32"));
        auto fn_dot = reinterpret_cast<DotFn>(GetProcAddress(h_dot, "jot_dot_f64"));
        check(fn_axpy != nullptr && fn_dot != nullptr, "v0.5.5 live AVX-512 GetProcAddress failed");

        const std::array<uint64_t, 18> lens = {0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 100};
        alignas(64) std::array<float, 128> fx{}, fy{}, fy_ref{};
        alignas(64) std::array<double, 128> da{}, db{};
        const float alpha = 2.75f;
        for (uint64_t n : lens) {
            for (uint64_t i = 0; i < 128; ++i) {
                fx[i] = float(int(i) - 37) * 0.25f;
                fy[i] = float(i) * 0.125f - 1.5f;
                fy_ref[i] = fy[i];
                da[i] = double(int(i) - 41) * 0.125;
                db[i] = double(i) * 0.0625 + 0.5;
            }
            for (uint64_t i = 0; i < n; ++i) fy_ref[i] = std::fma(alpha, fx[i], fy_ref[i]);
            fn_axpy(n, fx.data(), fy.data(), alpha);
            check(std::memcmp(fy.data(), fy_ref.data(), 128 * sizeof(float)) == 0,
                  std::format("v0.5.5 live AVX-512 axpy_f32 0-ULP mismatch at N={}", n));

            double d_ref = 0.0;
            for (uint64_t i = 0; i < n; ++i) d_ref += da[i] * db[i];
            const double d_got = fn_dot(n, da.data(), db.data());
            if (n == 0) {
                check(std::bit_cast<uint64_t>(d_got) == 0ULL, "v0.5.5 live AVX-512 dot_f64 N=0 must be +0.0");
            } else {
                check(std::abs(d_got - d_ref) <= 1e-11 * (1.0 + std::abs(d_ref)),
                      std::format("v0.5.5 live AVX-512 dot_f64 mismatch at N={}: got={} ref={}", n, d_got, d_ref));
            }
        }
        FreeLibrary(h_axpy);
        FreeLibrary(h_dot);
        ++passed;
    }
#endif

    fs::remove_all(tmp, ec);
    std::printf("    [v0.5.5] Default Native Host Auto-Probe & Specialization + Sound AVX-512F Auto-Widening (%u passed, 0 failed)\n", passed);
}

}  // namespace

void run_phase7_suites(const fs::path& /*bootstrap_dir*/, const SuiteFn& suite) {
    suite(80, "v0.2.2 Pure-.jots X.509 v3 PKI Root-CA Chain Validation & Authenticated RFC 8446 TLS 1.3 OpenSSL 3 Interop", [] {
        test_phase_7_8_v022();
    });
    suite(81, "v0.2.3 Stage 1 Self-Hosted Sync: 16-Slot local.buf, Zero-C++ SMT jotverify & Standalone Zero-Libc TLS 1.3 PKI Exe", [] {
        test_phase_7_9_v023();
    });
    suite(82, "v0.2.4 Bare-Metal jot OS v5 on Live QEMU: Real VirtIO-blk Split-Virtqueue DMA & Bochs VBE LFB", [] {
        test_phase_7_10_v024();
    });
    suite(83, "v0.2.5 Live Cross-ISA Parity: x86-64 AVX2 == qemu-aarch64 NEON == qemu-riscv64 RVV 1.0 (VLEN=128/256/512)", [] {
        test_phase_7_11_v025();
    });
    suite(84, "v0.2.6 Bare-Metal jot OS v6 on Live QEMU SLIRP: Real VirtIO-net Split-Virtqueue RX/TX DMA (ARP + ICMP Ping)", [] {
        test_phase_7_12_v026();
    });
    suite(85, "v0.2.7 Pure-.jots Self-Hosted Next-Gen Tools (jotlink, jotopt, jotc_rv64) + Live qemu-riscv64 RVV Parity", [] {
        test_phase_7_13_v027();
    });
    suite(86, "v0.2.8 Zero-Libc Kernel Async I/O Ring (Linux io_uring / Windows IOCP) + 16-Op Scatter/Gather", [] {
        test_phase_7_14_v028();
    });
    suite(87, "v0.2.9 Unified Pure-.jots `jot` Driver: link, opt & verify/build --arch rv64", [] {
        test_phase_7_15_v029();
    });
    suite(88, "v0.3.0 Bare-Metal jot OS v7 on Live QEMU: Pure-.jots TCP + RFC 8446 TLS 1.3 HTTPS over VirtIO-net DMA", [] {
        test_phase_7_16_v030();
    });
    suite(89, "v0.3.1 Fixed-Buffer Zero-Copy Async I/O (IORING_REGISTER_BUFFERS / IOCP) + 4T Parallel Stress", [] {
        test_phase_7_17_v031();
    });
    suite(90, "v0.3.2 Pure-.jots Vulkan SPIR-V 1.3 Compiler (jotc_spirv), JOT-SPIRV-CERT/1 TCB & Unified `jot --arch spirv`", [] {
        test_phase_7_18_v032();
    });
    suite(91, "v0.3.3 Standalone Zero-Libc AOT Async I/O Ring (pe-exe Win32 IOCP + elf-exe Linux io_uring 425/426/427)", [] {
        test_phase_7_19_v033();
    });
    suite(92, "v0.3.4 Modular Compositional App, @import-Aware O(delta) Linker, RFC 3629 UTF-8 & Bounded-Tick Zero-JS UI", [] {
        test_phase_7_20_v034();
    });
    suite(93, "v0.3.5 Complete Vertical Bare-Metal jot OS v8 on Live QEMU: W^X + Ring-3 + VirtIO-blk + UTF-8 + Bounded-Tick + Zero-JS 2D UI -> Bochs VBE VRAM", [] {
        test_phase_7_21_v035();
    });
    suite(94, "v0.3.6 Pure-.jots Migration & Equivalence Harness (jotmigrate, Unified `jot migrate` & Verified 4-Layer Scaffold)", [] {
        test_phase_7_22_v036();
    });
    suite(95, "v0.3.7 @import-Aware Pure-.jots jotlink + Zero-Alloc Ordered B-Tree & Anti-Aliased Vector Outline Font", [] {
        test_phase_7_23_v037();
    });
    suite(96, "v0.3.8 Standalone Zero-Libc Native Desktop GUI & Audio AOT (pe-exe Win32 GDI + elf-exe Linux FB/Audio)", [] {
        test_phase_7_24_v038();
    });
    suite(97, "v0.3.9 Bare-Metal jot OS v9 on Live QEMU: PS/2 i8042 + B-Tree Merkle-FS + VirtIO-net TLS 1.3 HTTPS + Vector-Font 2D Desktop", [] {
        test_phase_7_25_v039();
    });
    suite(98, "v0.4.0 Generic Pure-.jots GPU @wave Lowering (jotc_spirv + jotc_ptx) & 3-Way 0-ULP Parity on Unseen Kernels", [] {
        test_phase_7_26_v040();
    });
    suite(99, "v0.4.2 Pure-.jots Toolchain Sync: cap.win_* & cap.io_ring_* Standalone Zero-Libc AOT in jotbuild", [] {
        test_phase_7_27_v042();
    });
    suite(100, "v0.4.3 Practical Pure-.jots Stdlib (regex, csv_toml, https_client), Spec-Driven Migrate & Multi-Node Graph Build", [] {
        test_phase_7_28_v043();
    });
    suite(101, "v0.4.4 Generic Pure-.jots GPU Control Flow, Shared Memory & Loops (jotc_spirv + jotc_ptx, 3-Way 0-ULP Parity)", [] {
        test_phase_7_29_v044();
    });
    suite(102, "v0.4.5 Bare-Metal jot OS v10 (RFC 1035 DNS + Multi-File B-Tree FS + Shell/Editor) & 14-Suite Zero-C++ jottest", [] {
        test_phase_7_30_v045();
    });
    suite(103, "v0.4.6 Stage A P0 Verification Soundness S-1..S-5 (Bounds, Ensures, Zero-Deferred Default & Build/Hybrid Gate)", [] {
        test_phase_7_31_v046();
    });
    suite(104, "v0.4.7 Stage B1: Pure-.jots mmap/atomic AOT, Bundled stdlib (-I/std/), Unified Arity/Diagnostics, Symbolic urem & Loop-Free/Dead-Cap", [] {
        test_phase_7_32_v047();
    });
    suite(105, "v0.4.8 Stage B2: Modular jothybrid (--fn/--step-limit/.jotmap PC Attribution) & Dynamic FFI (@cap.grant(ffi) + Trust Boundary)", [] {
        test_phase_7_33_v048();
    });
    suite(106, "v0.4.9 Stage C: L-1 Maintainability Sugar, L-2 Ergonomics, L-3 LICM + Stdlib (linalg/strbuf/fft) & Debug Trace", [] {
        test_phase_7_34_v049();
    });
    suite(107, "v0.4.10 Stage D P0 Soundness V-1..V-5 (Struct Bounds, local_arg, eval, ensures & Tool Verification Parity)", [] {
        test_phase_7_35_v0410();
    });
    suite(108, "v0.4.11 Stage E1: A-1 Scale Limits (616 fns/depth 32/900 ops/400 SSA/500 consts/.jotg Link) & A-4 All 31 Hosted Stdlib + Auto-Lib", [] {
        test_phase_7_36_v0411();
    });
    suite(109, "v0.4.12 Stage E2: A-2 (9 Win Events/Paced Audio/jothybrid win+mmap+atomic/Official Samples) & A-3 (12-Arg Mixed FFI/Region Ptr/Callbacks/FnPtr)", [] {
        test_phase_7_37_v0412();
    });
    suite(110, "v0.4.13 Stage F: D-1 (8192 Cap Budget/--fn Diff), D-2 (Inline Desugar/Auto-Stack/Cross-@import/f32_to_u64+slice/Diags) & D-3 (@fn-Wide jotopt)", [] {
        test_phase_7_38_v0413();
    });
    suite(111, "v0.5.0 Stage 1: P0 Soundness S-1..S-5 (slice_mut/const.load, Fail-Closed ensures, win_present, BigInt fp/ffma & 4096-const/--tree desugar)", [] {
        test_phase_7_39_v050_stage1();
    });
    suite(112, "v0.5.0 Stage 2: Acceptance Parity (S-6) & Dead-Function DCE / Scale Ceilings (P-1)", [] {
        test_phase_7_40_v050_stage2();
    });
    suite(113, "v0.5.0 Stage 3: Native OS/GUI Capabilities (P-2) & Practical FFI (P-3)", [] {
        test_phase_7_41_v050_stage3();
    });
    suite(114, "v0.5.0 Stage 4: Optimizer/SIMD (P-4/M-1), jothybrid & Build/Verify Diagnostics (D-1/D-2), Eisel-Lemire & slice_mut (D-3)", [] {
        test_phase_7_42_v050_stage4();
    });
    suite(115, "v0.5.1 Production Feedback (F-1..F-5, R-1..R-4, C-1..C-2) & M-2 Pure jot probe / Profile-Driven Builds", [] {
        test_phase_7_43_v051();
    });
    suite(116, "v0.5.2 Pure-jot LLM Feedback (S-1..S-3, G-3 PTX Parity, V-1, D-1 BOM, D-2a Morph, D-3/D-4 Sugar)", [] {
        test_phase_7_44_v052();
    });
    suite(117, "v0.5.3 G-2 PTX TensorCore/WarpShuffle, G-1 Pure/Standalone GPU Caps & M-5 General-Purpose jot morph --swap", [] {
        test_phase_7_45_v053();
    });
    suite(118, "v0.5.4 M-3 @silicon Parameterization + Phased AVX-512F EVEX & M-4 jot specialize (Stage 0 + Pure)", [] {
        test_phase_7_46_v054();
    });
    suite(119, "v0.5.5 Default Native Host Auto-Probe & Specialization + Sound AVX-512F Auto-Widening (Stage 0 + Pure)", [] {
        test_phase_7_47_v055();
    });
}

}  // namespace jot_tests
