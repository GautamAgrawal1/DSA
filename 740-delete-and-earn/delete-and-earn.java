class Solution {
    public int deleteAndEarn(int[] nums) {
        int max=0;
        for(int i=0;i<nums.length;i++){
            if(max<nums[i]){
                max=nums[i];
            }
        }
        Map<Integer,Integer>map=new HashMap<>();
        int []dp=new int[max+1];
        for(int i=0;i<nums.length;i++){
            map.put(nums[i],map.getOrDefault(nums[i],0) +nums[i]);
        }
        dp[0]=0;
        if(max>=1){
            dp[1]=map.getOrDefault(1,0);
        }
        for(int i=2;i<max+1;i++){
            dp[i]=Math.max(dp[i-1],dp[i-2]+map.getOrDefault(i,0));
        }
        return dp[max];
    }
}