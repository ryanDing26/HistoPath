import re

def has_error(observation):
    """Returns True if error detected.

    This tracks for 3 keywords that catch nearly all errors:
    "Error", "Traceback", "command not found"

    Parameters
    ----------
    observations: str
        Observation block of code output being observed

    Returns
    -------
    bool
        Whether or not block contains an error
    """
    
    error_indicators = ['Error', 'Traceback', 'command not found']
    return any(indicator in observation for indicator in error_indicators)

def track_failures(log):
    full_log = '\n'.join(log) if isinstance(log, list) else str(log)
    observations = re.findall(r'<observation>(.*?)</observation>', full_log, re.DOTALL)
    
    failed = sum(1 for obs in observations if has_error(obs))
    total = len(observations)
    
    return {
        'total': total,
        'failed': failed,
        'success': total - failed,
        'failure_rate': failed / total if total > 0 else 0
    }