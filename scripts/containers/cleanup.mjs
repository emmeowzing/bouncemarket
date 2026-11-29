/**
 * Select expired, explicitly classified development versions from one complete inventory.
 * @param {Array<object>} versions GitHub package-version responses, never caller-mutated.
 * @param {Date} now One orchestration-owned current instant.
 * @returns {Array<object>} Versions older than two days; ambiguous and release-bearing inventories remain untouched.
 */
export function expiredDevelopmentVersions(versions, now) {
  const developmentTag = /^(?:edge|development|sha-[0-9a-f]{40}(?:-(?:amd64|arm64))?|development-[0-9a-f]{40}(?:-(?:amd64|arm64))?)$/;
  const tags = (version) => version.metadata?.container?.tags;
  // A release or unknown tag in this dedicated package stops all deletion, including potentially shared child manifests.
  if (versions.some((version) => !Array.isArray(tags(version)) || tags(version).some((tag) => !developmentTag.test(tag)))) {
    return [];
  }
  const cutoff = now.getTime() - 2 * 24 * 60 * 60 * 1000;
  return versions.filter((version) => {
    const created = Date.parse(version.created_at);
    return Number.isSafeInteger(version.id) && version.id > 0 && Number.isFinite(created) && created < cutoff && tags(version).length > 0;
  });
}

/**
 * Enforce the two-day policy only in the repository's separate development-image package.
 * @param {object} clients Official github-script Octokit, context and logging interfaces.
 * @returns {Promise<void>} Completes after bounded enumeration and authorized deletion; never operates on release packages.
 */
export default async function cleanup({ github, context, core }) {
  core.info('INFO Starting development-image retention review');
  const { data: repository } = await github.rest.repos.get(context.repo);
  if (repository.private !== false || !['User', 'Organization'].includes(repository.owner.type)) {
    throw new Error('Development retention requires the declared public repository and known owner kind');
  }
  const organization = repository.owner.type === 'Organization';
  const ownerKey = organization ? 'org' : 'username';
  const ownerPath = organization ? 'orgs/{org}' : 'users/{username}';
  const parameters = { [ownerKey]: context.repo.owner, package_type: 'container', package_name: `${context.repo.repo}-dev` };
  const versions = [];
  try {
    for await (const page of github.paginate.iterator(`GET /${ownerPath}/packages/{package_type}/{package_name}/versions`, { ...parameters, per_page: 100 })) {
      versions.push(...page.data);
      if (versions.length > 2000) throw new Error('Package inventory exceeded the reviewed deletion budget; no versions deleted');
    }
  } catch (error) {
    // An ambiguous 404 is unavailable evidence; it never authorizes deletion or establishes package absence.
    if (error.status === 404) {
      core.warning('Development package unavailable; retention was not applied and nothing was deleted');
      return;
    }
    throw error;
  }
  const selected = expiredDevelopmentVersions(versions, new Date());
  core.info(`INFO Selected ${selected.length} expired classified development versions from ${versions.length} observations`);
  for (const version of selected) {
    await github.request(`DELETE /${ownerPath}/packages/{package_type}/{package_name}/versions/{package_version_id}`, {
      ...parameters, package_version_id: version.id,
    });
  }
  core.info('INFO Completed development-image retention; release packages were outside the selected route');
}
