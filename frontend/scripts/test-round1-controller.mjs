import assert from 'node:assert/strict';
import test from 'node:test';
import { act } from 'react';
import { loadFlows, mountApp } from './fixtures/camera-speech-app.mjs';

const { App } = await loadFlows();
const storageKey = 'presence_control_token';
const token = 'fixture-first-tab-only';
const replay = ['setup', 'cleanup', 'setup'];

function store() {
  const items = new Map();
  return {
    getItem: key => items.get(key) ?? null,
    setItem: (key, value) => items.set(key, String(value)),
    removeItem: key => items.delete(key),
  };
}

// The server pairs on accept, before its first mode.state reaches JavaScript.
// Closing releases the online connection, never the persisted pairing. No test
// supplies is_controller or a token to a mounted App.
function pairingServer(acceptDuringSetup) {
  const localStorage = store(), trace = [];
  let paired = false, controller = null;
  function tab(name) {
    const sessionStorage = store(), sockets = [];
    class Wire extends EventTarget {
      static CONNECTING = 0; static OPEN = 1; static CLOSED = 3;
      readyState = Wire.CONNECTING;
      frames = [];
      sent = [];
      constructor(url) {
        super();
        this.url = String(url);
        this.id = name + sockets.push(this);
        // Legal race: the network thread can complete the upgrade before
        // StrictMode cleanup, with open/message events still queued on the page.
        if (acceptDuringSetup) this.accept();
      }
      snapshot() {
        return { type: 'mode.state', mode: 'private', mode_epoch: 1, turn_id: 0,
          provider_mode: 'replay', recent_events: [], is_controller: controller === this,
          controller_online: controller !== null, controller_paired: paired };
      }
      accept() {
        this.accepted = true;
        const first = !paired;
        if (first) { paired = true; controller = this; }
        trace.push(this.id + (first ? ' accepted/paired' : ' accepted/spectator'));
        this.frames.push({ ...this.snapshot(), ...(first && { control_token: token }) });
      }
      emit(type, fields = {}) {
        const event = Object.assign(new Event(type), fields);
        this.dispatchEvent(event);
        this['on' + type]?.(event);
      }
      open() {
        assert.equal(this.readyState, Wire.CONNECTING);
        if (!this.accepted) this.accept();
        this.readyState = Wire.OPEN;
        this.emit('open');
      }
      deliver() {
        assert.equal(this.readyState, Wire.OPEN);
        for (const frame of this.frames.splice(0)) {
          trace.push(this.id + ' received ' + (frame.is_controller ? 'controller' : 'spectator'));
          this.emit('message', { data: JSON.stringify(frame) });
        }
      }
      send(data) {
        assert.equal(this.readyState, Wire.OPEN);
        const frame = JSON.parse(data);
        this.sent.push(frame);
        if (frame.type === 'control.auth') {
          trace.push(this.id + ' auth');
          if (paired && frame.control_token === token && (!controller || controller === this)) {
            controller = this;
            this.frames.push(this.snapshot());
          } else this.frames.push({ type: 'control.denied', action: frame.type, reason: 'invalid_token' });
        }
        assert.notEqual(frame.type, 'control.reclaim', 'No one clicked takeover');
        if (frame.type === 'user.message') assert.equal(controller, this, 'Private send from an unbound socket');
      }
      close(code = 1000) {
        if (this.readyState === Wire.CLOSED) return;
        trace.push(this.id + (this.frames.some(f => f.control_token) ? ' closed before token delivery' : ' closed'));
        this.readyState = Wire.CLOSED;
        this.frames.length = 0;
        if (controller === this) controller = null;
        this.emit('close', { code, wasClean: code === 1000 });
      }
    }
    return { sockets, sessionStorage, options: { strictMode: true, WebSocket: Wire, sessionStorage, localStorage } };
  }
  return { tab, trace, localStorage, get controller() { return controller; } };
}

const sendButton = app => app.props(node => node.type === 'button' && node.props.type === 'submit', 'Send');
async function submit(app, value) {
  await act(async () => app.props(node => node.type === 'input' && 'value' in node.props, 'chat input').onChange({ target: { value } }));
  await act(async () => app.props(node => node.type === 'form', 'chat form').onSubmit({ preventDefault() {} }));
}

async function openPending(app, tab) {
  // Permit a deferred connect that cancels the discarded StrictMode setup.
  await app.elapse(0);
  if (!tab.sockets.some(w => w.readyState === 0)) await app.elapse(1000);
  const pending = tab.sockets.filter(w => w.readyState !== 3);
  assert.equal(pending.length, 1, 'Exactly one live transport for this tab');
  const [wire] = pending;
  await act(async () => wire.open());
  assert.equal(sendButton(app).disabled, true, 'An open socket alone must not unlock the private form');
  await act(async () => wire.deliver());
  return wire;
}

for (const early of [true, false]) {
  test('BUG09 StrictMode with empty pairing, second tab and reconnect / ' +
    (early ? 'server accepts before discarded effect cleanup' : 'server accepts after effect replay'), async t => {
    const server = pairingServer(early);
    t.after(() => t.diagnostic(server.trace.join(' → ')));
    const first = server.tab('A'), second = server.tab('B');
    assert.equal(server.controller, null);
    assert.equal(first.sessionStorage.getItem(storageKey), null);
    const app = await mountApp(t, App, { ...first.options, initialState: null });
    assert.deepEqual(app.effects, replay, 'The development StrictMode actually replayed the mounted effects');
    const owner = await openPending(app, first);
    assert.deepEqual({ ownsConnection: server.controller === owner, sendEnabled: !sendButton(app).disabled,
      savedCredential: first.sessionStorage.getItem(storageKey) === token },
    { ownsConnection: true, sendEnabled: true, savedCredential: true }, server.trace.join(' → '));
    assert.equal(server.localStorage.getItem(storageKey), null);
    await submit(app, '首个标签页发送');
    assert.deepEqual(owner.sent.filter(m => m.type === 'user.message').map(m => m.text), ['首个标签页发送']);

    await app.withSibling(second.options, async peer => {
      assert.deepEqual(peer.effects, replay);
      const observer = await openPending(peer, second);
      assert.equal(sendButton(peer).disabled, true);
      await submit(peer, '旁观页尝试私聊');
      assert.deepEqual(observer.sent.filter(m => ['control.auth', 'control.reclaim', 'user.message'].includes(m.type)), []);
      assert.equal(second.sessionStorage.getItem(storageKey), null);
      assert.equal(server.controller, owner, 'Opening another tab must leave the original controller online');
    });
    assert.equal(server.controller, owner);
    await act(async () => owner.close(1006));
    assert.equal(server.controller, null);
    assert.equal(sendButton(app).disabled, true);
    await app.elapse(1000);
    const replacement = await openPending(app, first);
    assert.notEqual(replacement, owner);
    assert.deepEqual(replacement.sent.filter(m => m.type === 'control.auth'), [{ type: 'control.auth', control_token: token }]);
    assert.equal(server.controller, replacement);
    assert.equal(sendButton(app).disabled, false);
    await submit(app, '重连后发送');
    assert.deepEqual(replacement.sent.filter(m => m.type === 'user.message').map(m => m.text), ['重连后发送']);
    assert.equal(server.localStorage.getItem(storageKey), null);
    assert.ok([...first.sockets, ...second.sockets].every(w => !w.url.includes(token)));
  });
}
