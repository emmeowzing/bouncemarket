import assert from 'node:assert/strict';
import test from 'node:test';
import { expiredDevelopmentVersions } from './cleanup.mjs';

const now = new Date('2026-11-28T12:00:00Z');
const version = (id, tags, created_at = '2026-11-25T12:00:00Z') => ({ id, created_at, metadata: { container: { tags } } });

test('development expiry preserves recent and unclassified content', () => {
  const old = version(1, ['sha-' + 'a'.repeat(40)]);
  const recent = version(2, ['edge'], '2026-11-28T11:00:00Z');
  const ambiguous = version(3, []);
  const source = [old, recent, ambiguous];
  const frozen = structuredClone(source);
  assert.deepEqual(expiredDevelopmentVersions(source, now), [old]);
  assert.deepEqual(source, frozen);
});

test('a release or unknown tag freezes the shared development inventory', () => {
  for (const tag of ['v1.2.3', 'custom', 'sha-unknown']) {
    assert.deepEqual(expiredDevelopmentVersions([version(1, ['edge']), version(2, [tag])], now), []);
  }
  assert.deepEqual(expiredDevelopmentVersions([version(1, ['edge'], 'unknown')], now), []);
});

for (const trigger of ['schedule', 'workflow_dispatch']) {
  test(`the ${trigger} route deletes only accepted expired development versions through the SDK`, async () => {
    const { readFile } = await import('node:fs/promises');
    const { default: cleanup } = await import('./cleanup.mjs');
    const event = JSON.parse(await readFile(new URL(`../../tests/fixtures/events/container-maintenance/${trigger}.json`, import.meta.url)));
    const [owner, repo] = event.repository.full_name.split('/');
    const deleted = [];
    const github = {
      rest: { repos: { get: async () => ({ data: event.repository }) } },
      paginate: { iterator: async function* (route, parameters) {
        assert.equal(route, 'GET /users/{username}/packages/{package_type}/{package_name}/versions');
        assert.equal(parameters.package_name, 'research-dev');
        yield { data: [version(1, ['edge'], '2000-01-01T00:00:00Z'), version(2, [])] };
      } },
      request: async (route, parameters) => {
        assert.equal(route, 'DELETE /users/{username}/packages/{package_type}/{package_name}/versions/{package_version_id}');
        deleted.push(parameters.package_version_id);
      },
    };
    await cleanup({ github, context: { repo: { owner, repo } }, core: { info() {}, warning() {} } });
    assert.deepEqual(deleted, [1]);
  });
}
